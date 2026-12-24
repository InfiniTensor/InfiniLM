"""VideoNSA prefill on the InfiniLM MLU stream with the release's InfiniOps and vendor attention kernels."""
import torch


_registration = None
_binding = None
_counts = {}


def hit(name):
    _counts[name] = _counts.get(name, 0) + 1


def calls():
    return dict(_counts)


def operators():
    global _binding
    if _binding is None:
        from . import nsa_ops as native
        for attr, name in (("_qpack", "pack_query"), ("_pack_exact", "pack_exact")):
            fn = getattr(native, attr)
            def counted(*args, launch=fn, symbol=name):
                error = launch(*args)
                if not error:
                    hit(symbol)
                return error
            setattr(native, attr, counted)
        _binding = native
    return _binding


def sparse_prefill(q, k, v, logits, vision):
    import torch_mlu_ops as tmo
    native = operators()
    t = q.shape[0]
    assert q.shape==(t,28,128) and k.shape==v.shape==(t,4,128) and q.dtype==torch.bfloat16
    mask = vision.to(q.dtype).view(t,1,1)
    gates = torch.sigmoid((logits.view(t,28,3)/0.3)*mask)
    q, k, v = q*mask, (k*mask).contiguous(), (v*mask).contiguous()
    q64 = torch.cat((q,q,q.new_zeros((t,8,128))),dim=1)
    nblocks = (t+63)//64
    stream = torch.mlu.current_stream(q.device).mlu_stream
    def pool(x):
        dst=x.new_empty((nblocks,4,128))
        if native._mean_pages(stream,x.data_ptr(),dst.data_ptr(),t):
            raise RuntimeError("VideoNSA mean_pages failed")
        hit("mean_pages")
        return dst
    kc, vc = pool(k), pool(v)
    positions = torch.arange(t,dtype=torch.int32,device=q.device)
    current = positions//64
    blocks = torch.arange(nblocks,dtype=torch.int32,device=q.device)
    forward = (current[:,None]+blocks[None,:]).clamp_max(nblocks-1).contiguous()
    length = (nblocks-current).contiguous()
    scale = 128**-0.5
    comp = torch.empty_like(q64)
    compression = tmo.single_query_cached_kv_attn(q64.unsqueeze(1),kc.unsqueeze(2),vc.unsqueeze(2),
                       comp.unsqueeze(1),forward,length,None,None,None,nblocks,-1,-1,scale,
                       return_lse=True,out_dtype=q.dtype,compute_dtype=torch.float32)
    lse = compression[1]
    hit("compression_attention")
    tables = torch.empty((4,t,32),dtype=torch.int32,device=q.device)
    context = torch.empty((4,t),dtype=torch.int32,device=q.device)
    if nblocks < 32:
        # Every causal block fits. Lengths mask padding and the partial current block.
        page = torch.arange(32,device=q.device,dtype=torch.int32).clamp_max(nblocks-1)
        tables.copy_(page.view(1,1,32))
        context.copy_((positions+1).view(1,t))
        hit("all_causal_blocks")
    else:
        native.nsa_select_block_tables(q64,kc,lse.reshape(t,64).float().contiguous(),scale,tables,context,stream=stream)
    selected = native.nsa_parallel_selection(q64,k,v,tables,context,scale,True).contiguous()
    hit("selected_attention")
    window = torch.empty_like(q64)
    cu = torch.tensor([0,t],dtype=torch.int32,device=q.device)
    tmo.flash_attention(q64,k,v,window,cu,cu,None,None,t,t,scale,True,
                        window_size_left=255,window_size_right=-1,compute_dtype=torch.float32,out_dtype=q.dtype)
    hit("window_attention")
    gate_parts = [g.contiguous() for g in gates.unbind(-1)]
    output = q.new_empty((t,28,128))
    args = [a.data_ptr() for a in (comp,selected,window,*gate_parts,output)]
    if native._LIB.cambricon_nsa_combine(stream,*args,t,64):
        raise RuntimeError("VideoNSA gated combine failed")
    hit("gated_combine")
    return output


