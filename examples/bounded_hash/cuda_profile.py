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

    with chdir(args.ops):
        available = _get_all_ops(
            ["cpu", "nvidia"],
            with_torch=True,
            with_native_flash=True,
            with_native_w4=True,
        )
    selected = {name: {"implementations": "all"} for name in available}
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
