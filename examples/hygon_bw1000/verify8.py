"""Greedy suffix proposals. No persistent caches or cross-request state."""
import os,time
from itertools import accumulate

def propose(history, depth):
    # Prefer recent continuations matching the longest available suffix.
    x=history[-128:]
    if len(x)<3 or depth<=0:
        return []
    # Examine suffix candidates in reverse recency order, extend matches
    # backwards, and stop as soon as the longest possible match is found.
    best=1; end=0
    for k in range(len(x)-1,1,-1):
        if x[k-1]!=x[-1] or x[k-2]!=x[-2]:
            continue
        n=2
        while n<min(k,12) and x[k-1-n]==x[-1-n]:
            n+=1
        if n>best:
            best=n;end=k
            if n==12:break
    if end:
        return (x[end:]*depth)[:depth]
    return []

def accept(draft, predicted):
    if len(predicted)!=len(draft)+1 or any(type(x)!=int or x<0 for x in predicted):
        raise RuntimeError("invalid target predictions")
    for j,token in enumerate(draft):
        if predicted[j]!=token:
            return predicted[:j+1]
    return predicted

def verify(runner, schedule, owner, core):
    if schedule.is_prefill and os.getenv('BW_HIST8'):
        import ctypes as ct
        from bw_load import pack
        bins=(ct.c_uint*129)()
        if not pack.read8(bins):
            print('HIST8',time.time_ns(),*bins,flush=True)
    t0=time.time_ns()
    if (schedule.is_prefill or runner.kv_connector or runner.pipeline_control or
        runner.speculative_runner or not runner.config.enable_graph or runner.config.cache_type!='paged'):
        return None
    reqs=schedule.scheduled_requests
    b=len(reqs)
    if not b or b>16:
        return None
    video=owner is not None
    if video:
        if (not os.getenv("BW_VVERIFY8") or type(runner.processor).__name__!='VideoNSAProcessor'
            or any(runner.processor._valid_media_bounds(r.processed_inputs) for r in reqs)):
            return None
    elif type(runner.processor).__name__!='BasicLLMProcessor':
        return None
    limit=int(os.environ['BW_NGRAM8'])
    # The small packed MoE path and grouped 235B path use different widths.
    packed_qwen = bool(os.getenv("BW_QVERIFY8") and os.getenv("BW_PM"))
    width=min(3 if packed_qwen and b<=4 else 4,limit//b)
    if width<2:
        return None
    # Amortize the extra expert reads when at least three quarters
    # of the active rows show a repeated eight-token suffix. No padding:
    # every extra row still needs a proposal and a full target prediction.
    if os.getenv("BW_QVERIFY8") and b>8:
        # Stop as soon as the threshold is known. This leaves the
        # candidate and all target-model verification decisions unchanged.
        required = b if packed_qwen else (3 * b + 3) // 4
        min_history = 13 if packed_qwen else 9
        for i, r in enumerate(reqs):
            g = r.generated_token_ids
            if len(g) >= min_history:
                suffix = g[-8:]
                if any(suffix == g[j-8:j] for j in range(len(g)-1, max(7, len(g)-65), -1)):
                    required -= 1
            if required == 0:
                break
            if required > b - i - 1:
                return None
    size=runner.config.block_size
    starts=[];drafts=[];tails=set()
    for r in reqs:
        sp=r.sampling_params
        if (sp.temperature!=0 or not sp.max_tokens or sp.stop or r.chunked_prefill_pending
            or not r.generated_token_ids or r.is_aborted() or not hasattr(r,'_local_notice6')):
            return None
        p=r.get_total_length()-1
        if (r.num_local_cached_tokens!=p or len(r.block_table)!=p//size+1 or
            r.slot_mapping!=[r.block_table[-1]*size+p%size] or r.block_table[-1] in tails):
            return None
        tails.add(r.block_table[-1])
        # Never allocate speculative pages or cross a page boundary.
        depth=min(width-1, size-1-p%size, sp.max_tokens-len(r.generated_token_ids)-1,
                  runner.config.max_cache_len-p-1)
        starts.append(p)
        drafts.append(propose(r.generated_token_ids,depth))
    if sum(map(len,drafts)) < max(1,b//3):
        return None
    if not video:
        # Keep verification on an existing graph. Truncate proposals only,
        # never skip a live request or introduce a synthetic writer.
        cap=b+sum(map(len,drafts))
        plans=[int(z) for z in os.environ['INFINILM_GRAPH_BATCH_SIZES'].split(',')]
        use=max((x for x in plans if b<x<=cap), default=0)
        if not use:
            return None
        for _ in range(cap-use):
            max(drafts,key=len).pop()
    if any(tails.intersection(r.block_table[:-1]) for r in reqs):
        return None
    # Every causal row writes its own KV slot at each layer, then attends
    # through that position only. The next step overwrites rejected slots.
    if video:
        from infinilm.llm.nsa_paged_owner import OwnerBatch, OwnerRow, finish_decode6
        expanded=[]
    tokens=[];past=[];slots=[];tables=[];params=[]
    cols=max(len(r.block_table) for r in reqs)
    for i,(r,p,d) in enumerate(zip(reqs,starts,drafts,strict=True)):
        if video:
            o=owner.rows[i]
            if o.past!=p or o.total!=p+1 or o.slots!=(r.slot_mapping[0],):
                raise RuntimeError("owner snapshot changed")
        for j,x in enumerate([r.generated_token_ids[-1]]+d):
            tokens.append(x);past.append(p+j)
            slot=r.slot_mapping[0]+j
            slots.append(slot)
            tables.append(r.block_table+[-1]*(cols-len(r.block_table)))
            s=r.sampling_params
            params.append((s.temperature,s.top_p,s.top_k))
            if video:
                expanded.append(OwnerRow(o.incarnation,o.revision,p+j,p+j+1,o.pages,(slot,)))
    total=[x+1 for x in past]
    cu=list(accumulate(total,initial=0))
    offsets=list(range(len(tokens)+1))
    if video:
        batch=OwnerBatch(owner.pool_epoch,size,owner.page_count,tuple(expanded))
        args=finish_decode6(runner.model_engine,batch,core,past,total,offsets,cu,tables,slots)
    else:
        def i32(x):return core.from_list(x,dtype=core.int32)
        args=dict(block_tables=i32(tables),slot_mapping=core.from_list(slots,dtype=core.int64),
                  past_kv_lengths=i32(past),total_kv_lengths=i32(total),cu_seqlens=i32(cu),input_offsets=i32(offsets))
    t1=time.time_ns()
    matrix=dict(**args,
        input_ids=core.from_list([tokens],dtype=core.int64),
        position_ids=core.from_list([past]*3 if video else past,dtype=core.int64),
        temperature=params[0][0],top_p=params[0][1],top_k=params[0][2],
        sampling_rows=params,random_values=[0.0]*len(tokens))
    t2=time.time_ns()
    sampled=runner.model_engine.forward(**matrix)
    t3=time.time_ns()
    out=sampled.to_numpy().tolist()
    t4=time.time_ns()
    if len(out)!=len(tokens):
        raise RuntimeError('missing verification rows')
    result=[];k=0
    for d in drafts:
        n=len(d)+1
        result.append(accept(d,out[k:k+n]))
        k+=n
    stats=runner.__dict__.setdefault('_verify_stats',[0,0,0,0])
    for j,v in enumerate([1,b,len(tokens)-b,sum(map(len,result))-b]):
        stats[j]+=v
    if stats[0]<=4 or stats[0]%100==0 or any(len(r.generated_token_ids)+len(a)>=r.sampling_params.max_tokens for r,a in zip(reqs,result)):
        print('VERIFY8',b,len(tokens),*stats,flush=True)
    if os.getenv("BW_TIME8"):
        print("TIME8",b,len(tokens),min(starts),max(starts),t0,t1,t2,t3,t4,time.time_ns(),flush=True)
    return result
