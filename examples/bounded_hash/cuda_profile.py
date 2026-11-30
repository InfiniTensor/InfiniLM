"""Write the full CPU/CUDA/Torch operator selection for the pinned SDK."""

import argparse
import json
import sys
from contextlib import chdir
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ops", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    scripts = args.ops.resolve() / "scripts"
    sys.path.insert(0, str(scripts))
    from generate_wrappers import _get_all_ops
    from ops_config import implementation_slot

    with chdir(args.ops):
        available = _get_all_ops(
            ["cpu", "nvidia"],
            with_torch=True,
            with_linked=True,
            with_native_flash=True,
            with_native_w4=True,
        )
        selected = {}
        for name, providers in available.items():
            # Link FlashInfer sampling. Other linked CUDA providers require
            # additional inference stacks and have native alternatives here.
            kept = [
                provider
                for provider in providers
                if "linked" not in provider.path.parts
                or name == "top_k_top_p_sampling_from_logits"
            ]
            if len(kept) == len(providers):
                selected[name] = {"implementations": "all"}
            elif kept:
                selected[name] = {
                    "implementations": sorted(
                        {implementation_slot(p.path) for p in kept}
                    )
                }
    profile = json.loads(
        (
            scripts
            / "configs/infiniops_ops_nvidia_dense_sampling_torch_free_no_marlin.json"
        ).read_text()
    )
    # The shared LM binary references APIs from other platforms, including Ascend weight layouts.
    for name, options in profile.items():
        if options.get("public_api_only"):
            selected.setdefault(name, options)
    args.output.write_text(json.dumps(selected, indent=2) + "\n")


if __name__ == "__main__":
    main()
