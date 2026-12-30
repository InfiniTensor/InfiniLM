"""Small runtime compatibility shim for the pinned Iluvatar vLLM plugin.

The installed plugin accesses ``quant_method.is_monolithic`` while some vLLM
0.26.0 builds expose the method without that property.  The Iluvatar modular
path is the safe default for unquantized MoE layers, so the missing property
can be supplied locally before vLLM starts its worker processes.
"""

from __future__ import annotations


def patch_unquantized_moe_api() -> None:
    try:
        from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
            UnquantizedFusedMoEMethod,
        )

        if not hasattr(UnquantizedFusedMoEMethod, "is_monolithic"):
            UnquantizedFusedMoEMethod.is_monolithic = property(lambda self: False)
    except Exception:
        # Keep this helper importable in environments without vLLM.
        pass

    try:
        from vllm.model_executor.layers.fused_moe.fused_moe import FusedMoEMethodBase

        if not hasattr(FusedMoEMethodBase, "is_monolithic"):
            FusedMoEMethodBase.is_monolithic = property(lambda self: False)
    except Exception:
        pass


def main() -> None:
    patch_unquantized_moe_api()
    from vllm.entrypoints.cli.main import main as vllm_main

    vllm_main()


if __name__ == "__main__":
    main()
