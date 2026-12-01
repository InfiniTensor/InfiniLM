"""Compile every LM source against the pinned SDK on a host-only CI runner.

Ops exports its public API without device implementations. This checks C++
interfaces, linking and Python binding compilation; it is not an inference or
operator correctness test, and this SDK must never be used for deployment.
"""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path


def main():
    repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument(
        "--sdk-source", type=Path, default=repo / "third_party/InfiniCore/submodules"
    )
    parser.add_argument("--json-source", type=Path, default=repo / "third_party/json")
    parser.add_argument("--parallel", type=int, default=2)
    parser.add_argument("--cxx11-abi", choices=("0", "1"), default="1")
    parser.add_argument(
        "--build-type",
        choices=("Release", "Debug", "RelWithDebInfo", "MinSizeRel"),
        default="Release",
    )
    args = parser.parse_args()
    root, stack = args.build_dir.resolve(), args.sdk_source.resolve()
    prefix = root / "ci-api-sdk"
    root.mkdir(parents=True, exist_ok=True)
    for name in ("InfiniRT", "InfiniOps", "InfiniCCL"):
        if not (stack / name / "CMakeLists.txt").is_file():
            parser.error(
                f"Missing pinned {name} sources; initialize recursive submodules"
            )
    profile = {}
    for header in sorted((stack / "InfiniOps/src/base").glob("*.h")):
        if re.search(
            r"class\s+\w+\s*(?:final\s*)?:\s*public\s+Operator\s*<", header.read_text()
        ):
            profile[header.stem] = {"public_api_only": True}
    if not profile:
        parser.error(
            "No SDK public operator declarations found; check the SDK API layout"
        )
    config = root / "api-only.json"
    content = json.dumps(profile, indent=2)
    if not config.exists() or config.read_text() != content:
        config.write_text(content)
    environment = {**os.environ, "CMAKE_BUILD_PARALLEL_LEVEL": str(args.parallel)}

    def run(*command):
        print("+", *map(str, command), flush=True)
        subprocess.run(list(map(str, command)), check=True, env=environment)

    def sdk_build(name, directory, *options):
        build = root / directory
        run(
            "cmake",
            "-S",
            stack / name,
            "-B",
            build,
            f"-DCMAKE_BUILD_TYPE={args.build_type}",
            f"-DCMAKE_INSTALL_PREFIX={prefix}",
            f"-DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI={args.cxx11_abi}",
            *options,
        )
        run("cmake", "--build", build, "--config", args.build_type)
        run("cmake", "--install", build, "--config", args.build_type)

    sdk_build("InfiniRT", "ci-rt", "-DWITH_CPU=ON", "-DAUTO_DETECT_DEVICES=OFF")
    sdk_build(
        "InfiniCCL",
        "ci-ccl",
        "-DWITH_OMPI=ON",
        "-DAUTO_DETECT_DEVICES=OFF",
        "-DAUTO_DETECT_BACKENDS=OFF",
        "-DBUILD_EXAMPLES=OFF",
    )
    sdk_build(
        "InfiniOps",
        "ci-ops",
        "-DWITH_CPU=ON",
        "-DWITH_TORCH=OFF",
        "-DWITH_LINKED=OFF",
        "-DAUTO_DETECT_DEVICES=OFF",
        "-DAUTO_DETECT_BACKENDS=OFF",
        "-DGENERATE_PYTHON_BINDINGS=OFF",
        f"-DINFINI_RT_ROOT={prefix}",
        f"-DPython_EXECUTABLE={sys.executable}",
        f"-DINFINI_OPS_OPS={config}",
        f"-DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON={args.json_source.resolve()}",
    )
    run(
        "cmake",
        "-S",
        repo,
        "-B",
        root / "ci-api-lm",
        f"-DINFINI_ROOT={prefix}",
        f"-DINFINILM_CXX11_ABI={args.cxx11_abi}",
        f"-DCMAKE_BUILD_TYPE={args.build_type}",
        "-DINFINILM_BUILD_PYTHON=ON",
        f"-DPython_EXECUTABLE={sys.executable}",
        "-DBUILD_TESTING=OFF",
    )
    run("cmake", "--build", root / "ci-api-lm", "--config", args.build_type)
    print(
        "All LM sources compiled against the real SDK public API; no numerical execution performed."
    )


if __name__ == "__main__":
    main()
