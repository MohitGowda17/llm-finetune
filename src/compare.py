"""python -m src.compare --run run1"""
import argparse, json
from pathlib import Path
from .common import read_jsonl, write_jsonl

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    run = ap.parse_args().run
    load = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
    base, tuned = load("results/baseline_test.json"), load(f"results/{run}_test.json")
    for field in ["data_sha256", "model", "settings"]:
        if base[field] != tuned[field]:
            raise SystemExit(f"Not comparable: '{field}' differs. Re-run both evaluations.")
    train = load(f"results/{run}_training.json")
    print("| Metric | Base | Fine-tuned |\n|---|---|---|")
    for m in ["exact_match", "token_f1"]:
        print(f"| {m} | {base[m]:.1%} | {tuned[m]:.1%} |")
    for lang, b in base["by_lang"].items():
        for m in ["exact_match", "token_f1"]:
            print(f"| {m} ({lang}, n={b['rows']}) | {b[m]:.1%} | {tuned['by_lang'][lang][m]:.1%} |")
    print(f"\nTest rows: {base['rows']} | Training: {train['train_minutes']} min | "
          f"GPU: {train['gpu']} | Peak memory: {train['peak_gpu_gb']} GB")
    pairs = zip(read_jsonl("results/baseline_test_predictions.jsonl"),
                read_jsonl(f"results/{run}_test_predictions.jsonl"))
    groups = {"wins": [], "losses": [], "both_wrong": []}
    for b, t in pairs:
        row = {"question": b["question"], "gold": b["answer"],
               "base": b["prediction"], "tuned": t["prediction"]}
        if t["token_f1"] > b["token_f1"]:
            groups["wins"].append(row)
        elif t["token_f1"] < b["token_f1"]:
            groups["losses"].append(row)
        elif not t["exact_match"]:
            groups["both_wrong"].append(row)
    for name, rows in groups.items():
        write_jsonl(f"results/{run}_{name}.jsonl", rows)
        print(f"{name}: {len(rows)}")

if __name__ == "__main__":
    main()
