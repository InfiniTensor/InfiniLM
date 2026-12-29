"""Generate an INFINI_OPS_OPS file from InfiniLM references and model requirements."""

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/infiniops"
CATALOG = CONFIG / "operators.json"
BASE = ROOT / "third_party/InfiniCore/submodules/InfiniOps/src/base"
# Infrastructure types in the public namespace, not operator classes.
TYPES = set(
    "CaptureHandle CapturePreparation Config DataType Device Handle HostInputLookup Operator Tensor TuningManager".split()
)
COMMENTS = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"', re.S)
REFERENCE = re.compile(r"\bops\s*::\s*((?:[a-z]\w*::)*[A-Z]\w*)")
DECLARATION = re.compile(r"\bclass\s+(\w+)\s*:\s*public\s+Operator\s*<")


def discover(source, base):
    names = {}
    for header in base.glob("*.h"):
        code = COMMENTS.sub(" ", header.read_text(encoding="utf-8"))
        ns = re.search(r"\bnamespace\s+infini::ops((?:::\w+)*)\s*\{", code)
        if ns:
            for cls in DECLARATION.findall(code):
                key = (ns[1] + "::" + cls).removeprefix("::")
                if key in names:
                    raise ValueError(f"ambiguous operator {key}: {header}")
                names[key] = header.stem
    if not names:
        raise ValueError(f"initialize the pinned InfiniOps submodule ({base})")
    found = {}
    for path in sorted(source.rglob("*")):
        if path.suffix not in {
            ".h",
            ".hh",
            ".hpp",
            ".c",
            ".cc",
            ".cpp",
            ".cxx",
            ".cu",
            ".cuh",
            ".mlu",
            ".inl",
        }:
            continue
        code = COMMENTS.sub(" ", path.read_text(encoding="utf-8"))
        for cls in REFERENCE.findall(code):
            if cls in TYPES or (cls.endswith("Config") and cls[:-6] in names):
                continue
            if cls not in names:
                raise ValueError(f"{path}: cannot resolve ops::{cls} against {base}")
            found.setdefault(names[cls], path.relative_to(source))
    if not found:
        raise ValueError(f"no operator references under {source}")
    return found


def unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate key {key}")
        obj[key] = value
    return obj


def read(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)


def merge(left, right):
    if left == "all" or right == "all":
        return "all"
    return sorted(set(left).union(right))


def validate(config, operators):
    if not isinstance(config, dict) or set(config) != {
        "groups",
        "guarded",
        "platforms",
    }:
        raise ValueError("expected groups, guarded and platforms")
    for field in ("platforms", "groups"):
        if not isinstance(config[field], dict) or not config[field]:
            raise ValueError(f"expected non-empty {field}")
    if (
        not isinstance(config["guarded"], list)
        or not all(isinstance(op, str) for op in config["guarded"])
        or set(config["guarded"]) - set(operators)
    ):
        raise ValueError("unknown guarded operator")
    groups = config["groups"]
    for group, selections in groups.items():
        if not isinstance(selections, dict) or not selections:
            raise ValueError(f"empty group: {group}")
        for op, slots in selections.items():
            if op not in operators:
                raise ValueError(f"{group}: unknown operator {op}")
            if slots != "all" and not (
                isinstance(slots, list)
                and slots
                and all(type(i) is int and 0 <= i < 32 for i in slots)
                and len(set(slots)) == len(slots)
            ):
                raise ValueError(f"{group}/{op}: invalid slots {slots}")
    for platform, models in config["platforms"].items():
        if not isinstance(models, dict) or not models:
            raise ValueError(f"{platform}: expected model profiles")
        for model, selected in models.items():
            if (
                not isinstance(selected, list)
                or not selected
                or not all(
                    isinstance(group, str) and group in groups for group in selected
                )
            ):
                raise ValueError(f"{platform}/{model}: invalid groups {selected}")


def resolve(config, operators, platform, models):
    choices = config["platforms"].get(platform, {})
    active = {}
    for model in models:
        if model not in choices:
            raise ValueError(f"unsupported {platform}/{model}, see --list")
        for group in choices[model]:
            for op, slots in config["groups"][group].items():
                active[op] = merge(active.get(op, []), slots)
    # Guarded APIs must stay absent to preserve the preprocessor fallback.
    return {
        op: {"implementations": active[op]}
        if op in active
        else {"public_api_only": True}
        for op in sorted(operators)
        if op in active or op not in config["guarded"]
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true", help="fail on catalog drift")
    action.add_argument("--sync", action="store_true", help="refresh operators.json")
    action.add_argument(
        "--list", action="store_true", help="list supported combinations"
    )
    action.add_argument("--platform")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    if bool(args.platform) != bool(args.models) or (args.output and not args.platform):
        parser.error("use --platform NAME --models NAME [NAME ...] [-o FILE]")
    config = read(CONFIG / "profiles.json")
    if args.list:
        for platform, models in config["platforms"].items():
            print(platform, *models)
        return
    found = discover(ROOT / "csrc", BASE)
    previous = read(CATALOG)
    if not isinstance(previous, list) or not all(
        isinstance(op, str) for op in previous
    ):
        raise ValueError(f"{CATALOG}: expected a list of operator names")
    for op in sorted(found.keys() - set(previous)):
        print(f"+ {op} (csrc/{found[op]})", file=sys.stderr)
    for op in sorted(set(previous) - found.keys()):
        print(f"- {op}", file=sys.stderr)
    validate(config, found)
    if args.sync:
        CATALOG.write_text(json.dumps(sorted(found), indent=2) + "\n", encoding="utf-8")
    elif args.check:
        if previous != sorted(found):
            parser.error(
                "run python scripts/infiniops_profile.py --sync and review model requirements"
            )
    else:
        result = resolve(config, found, args.platform, args.models)
        text = json.dumps(result, indent=2) + "\n"
        if args.output:
            args.output.write_text(text, encoding="utf-8")
        else:
            print(text, end="")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(str(exc))
