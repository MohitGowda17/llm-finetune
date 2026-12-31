"""Build English + Kannada intent data from MASSIVE (CC BY 4.0, Amazon Science).
python -m src.prepare_massive"""
import random
from pathlib import Path
from .common import write_jsonl, write_json, file_sha256

BASE = "hf://datasets/AmazonScience/massive@refs%2Fconvert%2Fparquet"
LANGS = {"en": "en-US", "kn": "kn-IN"}
SIZES = {"train": 3000, "validation": 500, "test": None}  # per language; None = all
NAMES = {"train": "train", "validation": "val", "test": "test"}
OUT = Path("data/massive")
SEED = 42

def pick_ids(id_to_intent, n, seed):
    """Take ids from each intent in turn, so rare intents are included."""
    if n is None:
        return sorted(id_to_intent)
    rng, buckets = random.Random(seed), {}
    for i in sorted(id_to_intent):
        buckets.setdefault(id_to_intent[i], []).append(i)
    for ids in buckets.values():
        rng.shuffle(ids)
    chosen = []
    while len(chosen) < n and any(buckets.values()):
        for name in sorted(buckets):
            if buckets[name] and len(chosen) < n:
                chosen.append(buckets[name].pop())
    return sorted(chosen)

def main():
    from datasets import load_dataset
    manifest, labels = {"seed": SEED}, None
    for split, n in SIZES.items():
        data = {}
        for lang, locale in LANGS.items():
            url = f"{BASE}/{locale}/massive-{split}.parquet"
            ds = load_dataset("parquet", data_files={"data": url})["data"]
            intent = ds.features["intent"]
            if not hasattr(intent, "int2str"):
                raise SystemExit("Intent names are missing from the download; stop here.")
            labels = labels or sorted(intent.names)
            data[lang] = {r["id"]: (r["utt"], intent.int2str(r["intent"])) for r in ds}
        shared = set(data["en"]) & set(data["kn"])
        ids = pick_ids({i: data["en"][i][1] for i in shared}, n, SEED)
        rows = [{"question": data[lang][i][0], "answer": data[lang][i][1],
                 "lang": lang, "group": i} for i in ids for lang in LANGS]
        path = OUT / f"{NAMES[split]}.jsonl"
        write_jsonl(path, rows)
        manifest[NAMES[split]] = {"rows": len(rows), "sha256": file_sha256(path)}
    write_json(OUT / "labels.json", labels)
    write_json(OUT / "manifest.json", manifest)
    print(len(labels), "intents", manifest)

if __name__ == "__main__":
    main()
