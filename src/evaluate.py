"""Score the base model or an adapter.
python -m src.evaluate --name baseline
python -m src.evaluate --name run1 --adapter outputs/run1/adapter"""
import argparse, time
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from .common import (load_config, read_jsonl, write_jsonl, write_json,
                     file_sha256, environment, chat_prompt)
from .metrics import exact_match, token_f1

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--name", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    args = ap.parse_args()
    cfg = load_config(args.config)
    data_path = Path(cfg["split_dir"]) / f"{args.split}.jsonl"
    rows = read_jsonl(data_path)

    tok = AutoTokenizer.from_pretrained(cfg["model_name"])
    tok.padding_side = "left"
    tok.pad_token = tok.pad_token or tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name"], dtype=torch.float16 if torch.cuda.is_available() else torch.float32)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()

    preds, start = [], time.time()
    for i in range(0, len(rows), cfg["eval_batch_size"]):
        batch = rows[i:i + cfg["eval_batch_size"]]
        texts = [tok.apply_chat_template(chat_prompt(cfg, r["question"]),
                 tokenize=False, add_generation_prompt=True) for r in batch]
        enc = tok(texts, return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=cfg["max_new_tokens"],
                                 do_sample=False, pad_token_id=tok.pad_token_id)
        new = out[:, enc["input_ids"].shape[1]:]
        for r, text in zip(batch, tok.batch_decode(new, skip_special_tokens=True)):
            text = text.strip()
            preds.append({**r, "prediction": text,
                          "exact_match": exact_match(text, r["answer"]),
                          "token_f1": token_f1(text, r["answer"])})

    by_lang = {}
    for lang in sorted({p["lang"] for p in preds}):
        part = [p for p in preds if p["lang"] == lang]
        by_lang[lang] = {"rows": len(part),
                         **{m: sum(p[m] for p in part) / len(part)
                            for m in ["exact_match", "token_f1"]}}

    result = {"name": args.name, "split": args.split, "data_sha256": file_sha256(data_path),
              "model": cfg["model_name"], "adapter": args.adapter, "rows": len(preds), "by_lang": by_lang,
              "exact_match": sum(p["exact_match"] for p in preds) / len(preds),
              "token_f1": sum(p["token_f1"] for p in preds) / len(preds),
              "eval_seconds": round(time.time() - start, 1),
              "settings": {k: cfg[k] for k in ["system_prompt", "max_new_tokens"]},
              **environment()}
    write_json(f"results/{args.name}_{args.split}.json", result)
    write_jsonl(f"results/{args.name}_{args.split}_predictions.jsonl", preds)
    print(result)

if __name__ == "__main__":
    main()
