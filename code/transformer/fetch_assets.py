"""Fetch the pinned assets for one task and verify them against the training files."""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from filelock import FileLock
from paths import ASSETS, ROOT


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(path, spec):
    if path.exists():
        if digest(path) != spec["sha256"]:
            raise ValueError(f"Checksum mismatch: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        with urlopen(spec["url"], timeout=180) as source, temp.open("wb") as target:
            shutil.copyfileobj(source, target, 1024 * 1024)
        if digest(temp) != spec["sha256"]:
            raise ValueError(f"Checksum mismatch: {path.name}")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=["sst2", "wiki"])
    task = parser.parse_args().task
    specs = json.loads((ROOT / "assets.json").read_text())
    groups = {"sst2", "roberta-large"} if task == "sst2" else {"wiki", "words"}
    ASSETS.mkdir(exist_ok=True, parents=True)
    with FileLock(str(ASSETS / (task + ".lock"))):
        for name, spec in specs.items():
            if name.split("/")[0] in groups and "url" in spec:
                fetch(ASSETS / name, spec)
        if task == "wiki":
            if not (ASSETS / "words").exists():
                from prepare import prepare
                prepare()
            for name, spec in specs.items():
                if name.startswith("words/") and digest(ASSETS / name) != spec["sha256"]:
                    raise ValueError(f"Checksum mismatch: {name}")
    print(f"{task} assets verified at {ASSETS}")


if __name__ == "__main__":
    main()
