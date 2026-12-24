Kernel sources from wlx419/InfiniLM at aa5ac250299d74ff65dc6832b840eea1f4b9211b under examples/cambricon/mlu580_adaptation/benchmarks/v2/suites/common/.
mamba.mlu is mamba_bang_ops_v2.mlu. videonsa.mlu is m4_infinilm_kernels.mlu.

From the same adaptation, the state kernel comes from companion/InfiniOps/patches/infiniops_0036_selective_state_update_indexed.patch (standalone export and MLU590 reduction adaptation). The sparse attention and ctypes bindings are adapted from benchmarks/closures_1206/m4_accelerated_attention.py and benchmarks/v2/suites/common/m4_patch_conv12.py. The reference directory retains the comparison operators from benchmarks/v2/m4_harness. This is a selective port, not a merge of the original branch.
