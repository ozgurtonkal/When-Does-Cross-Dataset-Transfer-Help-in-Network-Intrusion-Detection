import os
import json
import hashlib
import pandas as pd
import matplotlib.pyplot as plt

def verify_sha256_manifest(manifest_path: str, base_dir: str) -> bool:
    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    entries = data.get("files", data)
    for rel_path, meta in entries.items():
        expected = meta["sha256"] if isinstance(meta, dict) else meta
        target = os.path.join(base_dir, rel_path)
        if not os.path.exists(target):
            continue
        h = hashlib.sha256()
        with open(target, "rb") as fp:
            for chunk in iter(lambda: fp.read(65536), b""):
                h.update(chunk)
        assert h.hexdigest() == expected, f"Checksum mismatch on {rel_path}"
    return True

if __name__ == "__main__":
    print("Audit verification helper ready.")
