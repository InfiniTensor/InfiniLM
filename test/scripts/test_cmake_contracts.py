"""Build-system contracts without accelerator hardware or a production SDK.

The synthetic SDK tests dependency metadata and early failures only. Real SDK
builds and model execution remain separate hardware validation requirements.
"""

import ast
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

REPO = Path(__file__).resolve().parents[2]


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux SDK/link contract")
class CMakeContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which("cmake"):
            raise RuntimeError("CMake is required for build-system contract tests")
        cls.shared = tempfile.TemporaryDirectory(prefix="infinilm-cmake-fixtures-")
        cls.fixture = Path(cls.shared.name)
        project = cls.fixture / "sdk builder"
        project.mkdir()
        (project / "empty.cpp").write_text('extern "C" int fixture() { return 0; }\n')
        (project / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.24)\nproject(Fixture LANGUAGES CXX)\n"
            "foreach(name infiniops infinirt infiniccl)\n"
            "add_library(${name} SHARED empty.cpp)\nendforeach()\n"
        )
        cls.command(["cmake", "-S", str(project), "-B", str(project / "build")])
        cls.command(["cmake", "--build", str(project / "build"), "--parallel", "2"])

    @classmethod
    def tearDownClass(cls):
        cls.shared.cleanup()

    @staticmethod
    def command(args, ok=True, **kwargs):
        result = subprocess.run(args, capture_output=True, text=True, **kwargs)
        output = result.stdout + result.stderr
        if ok and result.returncode:
            raise AssertionError(f"{args!r}\n{output}")
        if not ok and not result.returncode:
            raise AssertionError(f"Expected failure: {args!r}\n{output}")
        return output

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="infinilm build contract ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source with spaces"
        self.source.mkdir()
        for name in ("CMakeLists.txt", "CMakePresets.json"):
            shutil.copy2(REPO / name, self.source / name)
        for name in ("cmake", "csrc", "test/native"):
            shutil.copytree(REPO / name, self.source / name)
        for name in ("third_party/json/single_include", "third_party/spdlog/include"):
            (self.source / name).mkdir(parents=True)
        self.sdk = self.root / "selected sdk"
        self.vendor = self.root / "external public headers"
        self.vendor.mkdir()
        (self.vendor / "vendor_api.h").write_text("#pragma once\n")
        self.make_sdk(self.sdk)
        self.build = self.root / "build with spaces"

    def make_sdk(self, prefix):
        for name in ("include/infini", "include/infiniccl", "lib"):
            (prefix / name).mkdir(parents=True)
        (prefix / "include/infini/rt.h").write_text("#include <vendor_api.h>\n")
        (prefix / "include/infini/ops.h").write_text("#pragma once\n")
        (prefix / "include/capture_handle.h").write_text("#pragma once\n")
        (prefix / "include/infiniccl/infiniccl.h").write_text("#pragma once\n")
        for package, component in (
            ("InfiniRT", "infinirt"),
            ("InfiniOps", "infiniops"),
            ("InfiniCCL", "infiniccl"),
        ):
            shutil.copy2(
                next((self.fixture / "sdk builder/build").rglob(f"lib{component}.so")),
                prefix / f"lib/lib{component}.so",
            )
            directory = prefix / "lib/cmake" / package
            directory.mkdir(parents=True)
            dependencies = ""
            if package == "InfiniRT":
                dependencies = f'set_property(TARGET {package}::{component} APPEND PROPERTY INTERFACE_INCLUDE_DIRECTORIES "{self.vendor}")\n'
            elif package == "InfiniOps":
                dependencies = "set_property(TARGET InfiniOps::infiniops PROPERTY INTERFACE_LINK_LIBRARIES InfiniRT::infinirt)\n"
            (directory / f"{package}Config.cmake").write_text(
                f"if(TARGET {package}::{component})\nreturn()\nendif()\n"
                'get_filename_component(_sdk "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)\n'
                f"add_library({package}::{component} SHARED IMPORTED)\n"
                f"set_target_properties({package}::{component} PROPERTIES\n"
                f'IMPORTED_LOCATION "${{_sdk}}/lib/lib{component}.so"\n'
                'INTERFACE_INCLUDE_DIRECTORIES "${_sdk}/include")\n' + dependencies
            )

    def configure(self, *extra, ok=True):
        return self.command(
            [
                "cmake",
                "-S",
                str(self.source),
                "-B",
                str(self.build),
                f"-DINFINI_ROOT={self.sdk}",
                "-DINFINILM_BUILD_PYTHON=OFF",
                *extra,
            ],
            ok=ok,
        )

    def test_exports_forward_public_headers_and_preserve_all_native_sources(self):
        self.configure()
        commands = json.loads((self.build / "compile_commands.json").read_text())
        production = {c["file"] for c in commands if "/csrc/" in c["file"]}
        expected = {
            str(p)
            for p in (self.source / "csrc").rglob("*")
            if p.suffix in {".cc", ".cpp", ".cxx"} and "pybind11" not in p.parts
        }
        self.assertEqual(production, expected)
        self.assertTrue(
            all(
                any(
                    str(self.vendor) in c["command"]
                    for c in commands
                    if c["file"] == source
                )
                for source in production
            )
        )
        self.assertFalse(
            any("nvcc" in c["command"] or " -x cuda" in c["command"] for c in commands)
        )
        self.command(
            [
                "cmake",
                "--build",
                str(self.build),
                "--config",
                "Release",
                "--target",
                "test_rank_barrier",
                "test_parallel_topology",
            ]
        )
        self.command(
            [
                "ctest",
                "--test-dir",
                str(self.build),
                "-C",
                "Release",
                "-R",
                "^(rank_barrier|parallel_topology)$",
                "--output-on-failure",
            ]
        )

    def test_offline_binding_headers_without_pybind11_package(self):
        python_headers = Path(sysconfig.get_path("include"))
        if not (python_headers / "Python.h").is_file():
            self.skipTest("Python development headers unavailable")
        headers = self.root / "offline headers"
        (headers / "pybind11").mkdir(parents=True)
        (headers / "pybind11/pybind11.h").touch()
        args = (
            "-DINFINILM_BUILD_PYTHON=ON",
            f"-DPython_EXECUTABLE={sys.executable}",
            "-DCMAKE_DISABLE_FIND_PACKAGE_pybind11=ON",
        )
        with patch.dict(
            os.environ,
            PYBIND11_INCLUDE=str(headers),
            PYTHON_INCLUDE_DIR=str(python_headers),
        ):
            self.configure(*args)
            commands = json.loads((self.build / "compile_commands.json").read_text())
            bindings = {c["file"] for c in commands if "/csrc/pybind11/" in c["file"]}
            self.assertTrue(bindings)
            self.assertEqual(
                {c["file"] for c in commands if str(headers) in c["command"]},
                bindings,
            )
            (headers / "pybind11/pybind11.h").unlink()
            output = self.configure(*args, ok=False)
            self.assertIn("PYBIND11_INCLUDE must contain", output)

    def test_incremental_new_source_fails_until_added_to_owning_manifest(self):
        self.configure()
        source = self.source / "csrc/models/new_family/new_model.cpp"
        source.parent.mkdir()
        source.write_text("void new_model() {}\n")
        args = ["cmake", "--build", str(self.build), "--target", "test_rank_barrier"]
        output = self.command(args, ok=False)
        self.assertIn("Unlisted production sources", output)
        self.assertIn("new_family/new_model.cpp", output)
        manifest = self.source / "csrc/models/CMakeLists.txt"
        with manifest.open("a") as stream:
            stream.write(
                "\ntarget_sources(infinilm_models PRIVATE new_family/new_model.cpp)\n"
            )
        self.command(args)
        commands = json.loads((self.build / "compile_commands.json").read_text())
        self.assertTrue(any(c["file"] == str(source) for c in commands))

    def test_incomplete_prefix_cannot_fall_back_to_another_sdk(self):
        other = self.root / "other sdk"
        self.make_sdk(other)
        (self.sdk / "lib/libinfiniccl.so").unlink()
        output = self.configure(f"-DCMAKE_PREFIX_PATH={other}", ok=False)
        self.assertIn("InfiniSDK_infiniccl_LIBRARY", output)

    def test_recorded_operators_still_require_the_ops_capture_header(self):
        (self.sdk / "include/capture_handle.h").unlink()
        output = self.configure("-DINFINILM_DEVICE_GRAPH=OFF", ok=False)
        self.assertIn("missing include/capture_handle.h", output)

    def test_cross_prefix_package_and_exported_library_are_rejected(self):
        other = self.root / "other sdk"
        self.make_sdk(other)
        output = self.configure(f"-DInfiniRT_DIR={other}/lib/cmake/InfiniRT", ok=False)
        self.assertIn("InfiniRT_DIR must belong to INFINI_ROOT", output)
        shutil.rmtree(self.build)
        config = self.sdk / "lib/cmake/InfiniRT/InfiniRTConfig.cmake"
        config.write_text(
            config.read_text().replace(
                "${_sdk}/lib/libinfinirt.so", str(other / "lib/libinfinirt.so")
            )
        )
        self.assertIn("exports a library outside", self.configure(ok=False))

    def test_sdk_and_abi_changes_require_a_new_build_tree(self):
        self.configure("-DINFINILM_CXX11_ABI=0")
        self.assertIn(
            "Use a fresh build directory",
            self.configure("-DINFINILM_CXX11_ABI=1", ok=False),
        )
        other = self.root / "other sdk"
        self.make_sdk(other)
        self.assertIn(
            "Use a fresh build directory",
            self.configure(f"-DINFINI_ROOT={other}", ok=False),
        )

    def test_legacy_sdk_requires_explicit_public_usage_requirements(self):
        shutil.rmtree(self.sdk / "lib/cmake")
        self.assertIn("package metadata is missing", self.configure(ok=False))
        self.assertIn(
            "public headers/dependencies do not compile",
            self.configure("-DINFINILM_SDK_MODE=LEGACY", ok=False),
        )
        self.configure(
            "-DINFINILM_SDK_MODE=LEGACY",
            f"-DINFINILM_TOOLKIT_INCLUDE_DIRS={self.vendor}",
        )

    def test_graph_capability_uses_sdk_api_and_explicit_on_fails_without_it(self):
        output = self.configure()
        self.assertIn("InfiniLM device graph: OFF (AUTO)", output)
        output = self.configure("-DINFINILM_DEVICE_GRAPH=ON", ok=False)
        self.assertIn("requires the SDK public graph API", output)
        self.assertIn(
            "InfiniLM device graph: OFF (OFF)",
            self.configure("-DINFINILM_DEVICE_GRAPH=OFF"),
        )
        with (self.sdk / "include/infini/rt.h").open("a") as stream:
            stream.write(
                """
namespace infini::rt::runtime {
using Stream = void*; using Graph = void*; using GraphExec = void*;
enum class StreamCaptureMode { kStreamCaptureModeRelaxed };
inline int StreamBeginCapture(Stream, StreamCaptureMode) { return 0; }
inline int StreamEndCapture(Stream, Graph*) { return 0; }
inline int GraphInstantiate(GraphExec*, Graph) { return 0; }
inline int GraphLaunch(GraphExec, Stream) { return 0; }
inline int StreamSynchronize(Stream) { return 0; }
inline int GraphExecDestroy(GraphExec) { return 0; }
inline int GraphDestroy(Graph) { return 0; }
}
"""
            )
        self.assertIn(
            "InfiniLM device graph: ON (ON)",
            self.configure("-DINFINILM_DEVICE_GRAPH=ON"),
        )

    def test_host_tests_need_no_sdk_or_python_and_support_multiconfig(self):
        generator = ["-G", "Ninja Multi-Config"] if shutil.which("ninja") else []
        self.configure("-DINFINI_ROOT=", "-DINFINILM_BUILD_RUNTIME=OFF", *generator)
        self.command(
            [
                "cmake",
                "--build",
                str(self.build),
                "--config",
                "Debug",
                "--parallel",
                "2",
            ]
        )
        self.command(
            [
                "ctest",
                "--test-dir",
                str(self.build),
                "-C",
                "Debug",
                "--output-on-failure",
            ]
        )


class PackagingConfiguration(unittest.TestCase):
    def setUp(self):
        tree = ast.parse((REPO / "setup.py").read_text())
        function = next(
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "build_cpp_module"
        )
        self.calls = []
        self.stage = Mock()
        self.namespace = {
            "os": os,
            "shlex": __import__("shlex"),
            "sys": sys,
            "Path": Path,
            "PROJECT_ROOT": REPO,
            "subprocess": Mock(run=lambda args, **kw: self.calls.append(args)),
            "reject_legacy_native_artifacts": Mock(),
            "stage_runtime_dependencies": self.stage,
            "source_stack_prefix": lambda: Path("/selected-sdk"),
            "root_extension": Mock(),
        }
        exec(
            compile(
                ast.Module(body=[function], type_ignores=[]),
                str(REPO / "setup.py"),
                "exec",
            ),
            self.namespace,
        )

    def test_custom_build_directory_is_used_for_configure_build_and_install(self):
        with patch.dict(
            os.environ,
            {
                "INFINILM_BUILD_SYSTEM": "cmake",
                "INFINILM_CMAKE_BUILD_DIR": "build/custom tree",
                "CMAKE_ARGS": "-DCMAKE_POSITION_INDEPENDENT_CODE=ON",
            },
        ):
            self.namespace["build_cpp_module"]()
        path = str((REPO / "build/custom tree").resolve())
        self.assertEqual(self.calls[0][self.calls[0].index("-B") + 1], path)
        self.assertEqual(self.calls[1][2], path)
        self.assertEqual(self.calls[2][2], path)

    def test_conflicting_cmake_action_is_rejected_before_staging(self):
        for argument in (
            "-B/another/tree",
            "-S /other/source",
            "--preset=release",
            "--build other",
        ):
            with (
                self.subTest(argument=argument),
                patch.dict(
                    os.environ,
                    {"INFINILM_BUILD_SYSTEM": "cmake", "CMAKE_ARGS": argument},
                ),
            ):
                with self.assertRaisesRegex(ValueError, "CMAKE_ARGS cannot override"):
                    self.namespace["build_cpp_module"]()
        self.stage.assert_not_called()
        self.assertFalse(self.calls)

    def test_invalid_selector_is_rejected_before_staging(self):
        with patch.dict(os.environ, {"INFINILM_BUILD_SYSTEM": "unknown"}):
            with self.assertRaisesRegex(ValueError, "must be cmake or xmake"):
                self.namespace["build_cpp_module"]()
        self.stage.assert_not_called()
        self.assertFalse(self.calls)

    def test_xmake_keeps_legacy_commands_and_ignores_cmake_arguments(self):
        output = io.StringIO()
        with (
            patch.dict(
                os.environ,
                {"INFINILM_BUILD_SYSTEM": "xmake", "CMAKE_ARGS": "'unclosed"},
            ),
            contextlib.redirect_stderr(output),
        ):
            self.namespace["build_cpp_module"]()
        self.assertEqual(
            self.calls,
            [
                ["xmake", "build", "infinilm_runtime"],
                ["xmake", "install", "infinilm_runtime"],
                ["xmake", "build", "_infinilm"],
                ["xmake", "install", "_infinilm"],
            ],
        )
        self.assertIn("InfiniLM xmake build is deprecated", output.getvalue())


if __name__ == "__main__":
    unittest.main()
