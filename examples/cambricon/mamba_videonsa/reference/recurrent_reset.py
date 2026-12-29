"""MLU vLLM compatibility experiment for independent, synchronous batches only."""

import torch
from vllm.v1.attention.backends import mamba_attn

split = mamba_attn.split_decodes_and_prefills


def zero_state_decode(meta, **kw):
    if meta.max_query_len != 1:
        raise RuntimeError("Only one-token chunks supported")
    kw["treat_short_extends_as_decodes"] = True
    return split(meta, **kw)


class Reset:
    def reset_mamba(self):
        cleared = 0
        for mod in self.model_runner.model.modules():
            if type(mod).__name__ == "MambaMixer":
                conv, ssm = mod.kv_cache
                conv.zero_()
                ssm.zero_()
                cleared += 1
        assert cleared == 48, cleared
        torch.mlu.synchronize()
        return cleared
