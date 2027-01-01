"""Materialize the exact UTF-8 WikiText-2 raw test corpus outside the checkout."""
import argparse
import hashlib
import os
from pathlib import Path

DIGEST = "aca2f46735043bcfd0a44eca981d04627b9cdf74c4c9a04bf0856d04066f58fc"


def verify(data):
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("WikiText test digest mismatch (check split, UTF-8 and newlines)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Existing exact text for offline use")
    parser.add_argument("--output", type=Path, default=os.getenv("CORPUS"))
    args = parser.parse_args()
    if not args.output:
        parser.error("Specify --output or source env.sh")
    if args.source:
        data = args.source.read_bytes()
    else:
        from datasets import load_dataset

        rows = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        if len(rows) != 4358:
            raise ValueError(f"Expected 4358 records, got {len(rows)}")
        data = "\n".join(row["text"] for row in rows).encode("utf-8")
    verify(data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        verify(args.output.read_bytes())
    else:
        with args.output.open("xb") as output:
            output.write(data)
    print(DIGEST, args.output)


if __name__ == "__main__":
    main()
