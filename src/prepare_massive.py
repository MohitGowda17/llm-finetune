"""Build English + Kannada intent data from MASSIVE (CC BY 4.0, Amazon Science).
python -m src.prepare_massive"""
import json, random, tarfile, urllib.request
from pathlib import Path
from .common import write_jsonl, write_json, file_sha256

URL = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz"
ARCHIVE = Path("outputs/massive-1.1.tar.gz")
PARTITIONS = {"train": "train", "validation": "dev", "test": "test"}
LANGS = {"en": "en-US", "kn": "kn-IN"}
SIZES = {"train": 600, "validation": 100, "test": 300}  # per language  # per language; None = all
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

def read_locale(tar, locale):
    name = next(n for n in tar.getnames()
                if n.endswith(f"data/{locale}.jsonl") and "/._" not in n)
    return [json.loads(line) for line in tar.extractfile(name).read().decode("utf-8").splitlines() if line]

def main():
    if not ARCHIVE.exists():
        ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading MASSIVE...")
        part = ARCHIVE.with_suffix(".part")
        urllib.request.urlretrieve(URL, part)
        part.rename(ARCHIVE)
    with tarfile.open(ARCHIVE) as tar:
        raw = {lang: read_locale(tar, locale) for lang, locale in LANGS.items()}
    labels = sorted({r["intent"] for rows in raw.values() for r in rows})
    manifest = {"seed": SEED}
    for split, n in SIZES.items():
        data = {lang: {r["id"]: (r["utt"], r["intent"]) for r in rows
                       if r["partition"] == PARTITIONS[split]}
                for lang, rows in raw.items()}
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
