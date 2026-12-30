"""python -m src.train --run run1 [--lr 1e-4] [--epochs 5]"""
import argparse, time
from pathlib import Path
from .common import (load_config, read_jsonl, write_json, file_sha256,
                     environment, chat_prompt)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--run", required=True)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--epochs", type=float)
    args = ap.parse_args()
    cfg = load_config(args.config)
    t, lora = cfg["train"], cfg["lora"]
    lr, epochs = args.lr or t["learning_rate"], args.epochs or t["epochs"]

    if cfg["use_unsloth"]:  # must be imported before transformers, trl and peft
        from unsloth import FastLanguageModel
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from trl import SFTConfig, SFTTrainer
    set_seed(cfg["seed"])

    peft_config = None
    if cfg["use_unsloth"]:
        model, tok = FastLanguageModel.from_pretrained(
            cfg["model_name"], max_seq_length=cfg["max_length"], load_in_4bit=False)
        model = FastLanguageModel.get_peft_model(
            model, r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
            target_modules=lora["target_modules"], random_state=cfg["seed"])
    else:
        tok = AutoTokenizer.from_pretrained(cfg["model_name"])
        model = AutoModelForCausalLM.from_pretrained(cfg["model_name"], dtype=torch.float32)
        peft_config = LoraConfig(
            r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
            target_modules=lora["target_modules"], task_type="CAUSAL_LM")

    def load(split):
        path = Path(cfg["split_dir"]) / f"{split}.jsonl"
        return Dataset.from_list([
            {"prompt": chat_prompt(cfg, r["question"]),
             "completion": [{"role": "assistant", "content": r["answer"]}]}
            for r in read_jsonl(path)]), file_sha256(path)
    (train_ds, train_hash), (val_ds, val_hash) = load("train"), load("val")

    out = Path("outputs") / args.run
    sft = SFTConfig(
        output_dir=str(out), learning_rate=lr, num_train_epochs=epochs,
        per_device_train_batch_size=t["batch_size"], per_device_eval_batch_size=t["batch_size"],
        gradient_accumulation_steps=t["grad_accum"], max_length=cfg["max_length"],
        completion_only_loss=True, fp16=torch.cuda.is_available(), bf16=False,
        logging_steps=5, eval_strategy="epoch", save_strategy="no",
        report_to="none", seed=cfg["seed"])
    trainer = SFTTrainer(model=model, args=sft, train_dataset=train_ds,
                         eval_dataset=val_ds, processing_class=tok, peft_config=peft_config)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    trainer.train()
    seconds = time.time() - start
    trainer.save_model(str(out / "adapter"))

    peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0
    write_json(f"results/{args.run}_training.json", {
        "run": args.run, "model": cfg["model_name"], "learning_rate": lr, "epochs": epochs,
        "lora": lora, "batch": t, "seed": cfg["seed"], "unsloth": cfg["use_unsloth"],
        "train_sha256": train_hash, "val_sha256": val_hash,
        "train_minutes": round(seconds / 60, 2), "peak_gpu_gb": round(peak, 2),
        "loss_log": trainer.state.log_history, **environment()})

if __name__ == "__main__":
    main()
