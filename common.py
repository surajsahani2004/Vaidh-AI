"""Shared local storage. JSON text offsets are Unicode, zero based and end exclusive."""
from pathlib import Path
import json
import hashlib
import os
import tempfile
import unicodedata

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "artifacts"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(name):
    with (DATA / name).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
        if path.suffix == ".jsonl":
            for row in obj:
                print(json.dumps(row, ensure_ascii=False), file=f)
        else:
            json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
    os.replace(f.name, path)


def clean(t):
    return " ".join(unicodedata.normalize("NFKC", t).split())


def matter(client):
    if client not in ("a", "b"):
        raise PermissionError("Unknown client")
    return "matter-" + client
