import io
import json
import runpy
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from scripts import infiniops_profile as profile


class ProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = profile.read(profile.CONFIG / "profiles.json")
        cls.catalog = profile.read(profile.CATALOG)

    def test_pinned_static_profiles(self):
        for platform in ("nvidia", "moore", "metax", "ascend"):
            with self.subTest(platform=platform):
                baseline = (
                    profile.BASE.parents[1]
                    / "scripts/configs"
                    / f"ops_{platform}_llama31_8b_static_greedy.json"
                )
                expected = profile.read(baseline)
                actual = profile.resolve(self.config, self.catalog, platform, ["llama"])

                # New API-only entries need not exist in older upstream snapshots.
                def active(ops):
                    return {op: v for op, v in ops.items() if "implementations" in v}

                self.assertEqual(active(expected), active(actual))

    def test_every_profile(self):
        profile.validate(self.config, self.catalog)
        load = runpy.run_path(str(profile.BASE.parents[1] / "scripts/ops_config.py"))[
            "load_ops_config"
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ops.json"
            for platform, models in self.config["platforms"].items():
                for model in models:
                    with self.subTest(platform=platform, model=model):
                        result = profile.resolve(
                            self.config, self.catalog, platform, [model]
                        )
                        path.write_text(json.dumps(result))
                        parsed = load(path)
                        self.assertEqual(set(parsed), set(result))
                        self.assertTrue(
                            set(self.catalog) - set(self.config["guarded"])
                            <= set(parsed)
                        )
                        self.assertTrue(
                            any("implementations" in entry for entry in result.values())
                        )

    def test_cmake_initial_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.20)\nproject(profile NONE)\n"
                'if(NOT EXISTS "${INFINI_OPS_OPS}")\nmessage(FATAL_ERROR "missing profile")\nendif()\n'
            )
            build = root / "build"
            for models in ("qwen3;llama", "llama"):
                subprocess.run(
                    [
                        "cmake",
                        "-S",
                        tmp,
                        "-B",
                        str(build),
                        f"-DPython_EXECUTABLE={sys.executable}",
                        "-DINFINILM_PLATFORM=nvidia",
                        f"-DINFINILM_MODELS={models}",
                        "-C",
                        str(profile.ROOT / "scripts/infiniops_profile.cmake"),
                    ],
                    check=True,
                )
                self.assertEqual(
                    profile.read(build / "infinilm_ops.json"),
                    profile.resolve(
                        self.config, self.catalog, "nvidia", models.split(";")
                    ),
                )

    def test_multi_model(self):
        def nv(*models):
            return profile.resolve(self.config, self.catalog, "nvidia", models)

        combined = nv("llama", "qwen3")
        self.assertEqual(combined, nv("qwen3", "llama", "qwen3"))
        self.assertEqual(combined["mul"], {"implementations": [0]})
        self.assertEqual(combined["triu"], {"implementations": [0]})
        self.assertEqual(
            combined["top_k_top_p_sampling_from_logits"], {"implementations": [16]}
        )
        self.assertEqual(
            nv("llama")["flash_attn_varlen_func"], {"public_api_only": True}
        )
        self.assertEqual(nv("qwen3")["triu"], {"public_api_only": True})
        self.assertEqual(profile.merge([8, 0], [8, 16]), [0, 8, 16])
        self.assertEqual(profile.merge("all", [0]), "all")
        self.assertEqual(profile.merge([8], "all"), "all")

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            profile.resolve(self.config, self.catalog, "mars", ["qwen3"])
        for slots in ([], [True], [32], [-1], [0, 0], "0"):
            with self.assertRaises(ValueError):
                profile.validate(
                    {**self.config, "groups": {"dense": {"add": slots}}}, self.catalog
                )
        with self.assertRaises(ValueError):
            json.loads('{"x":1,"x":2}', object_pairs_hook=profile.unique)
        with self.assertRaises(ValueError):
            profile.validate(self.config, set(self.catalog) - {"gemm"})

    def test_new_reference_before_and_after_sync(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "csrc"
            source.mkdir()
            path = source / "new.cpp"
            path.write_text(
                '/* ops::Unknown */ "ops::Unknown"; // ops::Unknown\ninfini::ops::Softmax::Make();\n'
            )
            self.assertEqual(set(profile.discover(source, profile.BASE)), {"softmax"})
            path.write_text("infini::ops::Unknown();")
            with self.assertRaisesRegex(ValueError, "Unknown"):
                profile.discover(source, profile.BASE)

            catalog = root / "operators.json"
            catalog.write_text(json.dumps(self.catalog))
            output = root / "out.json"
            path.write_text("infini::ops::Abs::Make();")
            found = {name: Path("existing.cpp") for name in self.catalog}
            found.update(profile.discover(source, profile.BASE))
            with (
                redirect_stderr(io.StringIO()) as log,
                patch.object(profile, "CATALOG", catalog),
                patch.object(profile, "discover", return_value=found),
            ):

                def run(*args):
                    with patch.object(sys, "argv", ["profile", *args]):
                        profile.main()

                with self.assertRaises(SystemExit) as error:
                    run("--check")
                self.assertNotEqual(error.exception.code, 0)
                self.assertIn("+ abs (csrc/new.cpp)", log.getvalue())
                for platform, models in self.config["platforms"].items():
                    run("--platform", platform, "--models", *models, "-o", str(output))
                    self.assertEqual(
                        profile.read(output)["abs"], {"public_api_only": True}
                    )
                run("--sync")
                run("--check")
                self.assertIn("abs", profile.read(catalog))
