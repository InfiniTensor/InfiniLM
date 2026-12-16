"""Create local decoder views with a RoPE table matching the serving limit."""

import json
import sys
from pathlib import Path

source, target = (Path(a).resolve() for a in sys.argv[1:])
for name in ("qtext", "ftext"):
    folder = target / name
    folder.mkdir(parents=True, exist_ok=False)
    for path in (source / name).iterdir():
        if path.name == "config.json":
            config = json.loads(path.read_text())
            assert config["max_position_embeddings"] >= 4352
            config["max_position_embeddings"] = 4352
            (folder / path.name).write_text(json.dumps(config, indent=2) + "\n")
        else:
            (folder / path.name).symlink_to(path)
