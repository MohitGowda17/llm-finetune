"""Clean the raw data and split it: python -m src.data"""
import argparse, hashlib, unicodedata
from pathlib import Path
from .common import load_config, read_jsonl, write_jsonl, write_json, file_sha256

def key(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())

def split_rows(rows, seed, val_frac, test_frac):
    """A question's split depends only on its text and the seed,
    so adding data later never moves an old example between splits."""
    seen, splits = {}, {"train": [], "val": [], "test": []}
    for i, row in enumerate(rows, 1):
        q, a = str(row.get("question", "")).strip(), str(row.get("answer", "")).strip()
        if not q or not a:
            raise ValueError(f"row {i}: needs a non-empty 'question' and 'answer'")
        k = key(q)
        if k in seen:
            if seen[k] != key(a):
                raise ValueError(f"row {i}: repeated question with a different answer: {q}")
            continue
        seen[k] = key(a)
        # Rows sharing a "group" (e.g. one fact in both languages) stay in one split.
        group = str(row.get("group") or "").strip()
        lang = row.get("lang") or ("kn" if any("\u0c80" <= c <= "\u0cff" for c in q) else "en")
        x = int(hashlib.sha256(f"{seed}:{key(group) if group else k}".encode()).hexdigest()[:8], 16) / 16**8
        name = "test" if x < test_frac else "val" if x < test_frac + val_frac else "train"
        splits[name].append(
            {"question": q, "answer": a, "lang": lang, "group": group})
    for part in splits.values():
        part.sort(key=lambda r: key(r["question"]))
    return splits

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    cfg = load_config(ap.parse_args().config)
    splits = split_rows(read_jsonl(cfg["raw_data"]), cfg["seed"],
                        cfg["val_fraction"], cfg["test_fraction"])
    manifest = {"seed": cfg["seed"]}
    for name, rows in splits.items():
        if not rows:
            raise ValueError(f"'{name}' split is empty; add more data")
        path = Path(cfg["split_dir"]) / f"{name}.jsonl"
        write_jsonl(path, rows)
        manifest[name] = {"rows": len(rows), "sha256": file_sha256(path)}
    write_json(Path(cfg["split_dir"]) / "manifest.json", manifest)
    print(manifest)

if __name__ == "__main__":
    main()
