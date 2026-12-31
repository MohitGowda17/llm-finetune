import hashlib, json, platform
from importlib import metadata
from pathlib import Path
import yaml

def load_config(path="configs/config.yaml"):
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if cfg.get("labels_file"):  # put the allowed labels in the prompt
        labels = json.loads(Path(cfg["labels_file"]).read_text(encoding="utf-8"))
        cfg["system_prompt"] += " Intents: " + ", ".join(labels)
    return cfg

def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)

def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def environment():
    import torch
    versions = {}
    for p in ["torch", "transformers", "peft", "trl", "datasets", "unsloth"]:
        try:
            versions[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return {"gpu": gpu, "python": platform.python_version(), "versions": versions}

def chat_prompt(cfg, question):
    return [{"role": "system", "content": cfg["system_prompt"]},
            {"role": "user", "content": question}]
