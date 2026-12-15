"""Level 5: fine-tune Model 1 with LoRA on our flashcards -> Model 2.

Dry run (64 cards, 1 epoch):  .venv/bin/modal run level5_train.py --n-train 64 --epochs 1 --run dry
Real run (2,000 cards, 2 ep): .venv/bin/modal run level5_train.py --n-train 2000 --epochs 2 --run model2
"""

import json
import math
import time

import modal

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

app = modal.App("fde-level5")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.15.0", "transformers==5.24.1", "accelerate==1.16.0", "peft==0.22.0")
    .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})  # less wasted GPU memory
    .add_local_python_source("task", "labels")
)
hf_cache = modal.Volume.from_name("fde-hf-cache", create_if_missing=True)
models = modal.Volume.from_name("fde-models", create_if_missing=True)  # checkpoints + finished models


# --- 1. Turn one flashcard into numbers the model can learn from -------------
def make_example(tok, text, label):
    """Prompt tokens are masked with -100 so the loss only counts the answer tokens."""
    import task
    from labels import LABELS

    prompt = tok.apply_chat_template(task.build_messages(text, LABELS),
                                     tokenize=False, add_generation_prompt=True)
    prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tok(label + tok.eos_token, add_special_tokens=False)["input_ids"]
    return {"input_ids": prompt_ids + answer_ids,
            "labels": [-100] * len(prompt_ids) + answer_ids}


def batches(examples, size, pad_id, shuffle_seed=None):
    """Group examples into padded batches (pad on the right for training)."""
    import random

    import torch

    order = list(range(len(examples)))
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(order)
    for i in range(0, len(order), size):
        chunk = [examples[j] for j in order[i:i + size]]
        width = max(len(e["input_ids"]) for e in chunk)
        ids = torch.full((len(chunk), width), pad_id)
        lab = torch.full((len(chunk), width), -100)
        mask = torch.zeros((len(chunk), width), dtype=torch.long)
        for k, e in enumerate(chunk):
            n = len(e["input_ids"])
            ids[k, :n] = torch.tensor(e["input_ids"])
            lab[k, :n] = torch.tensor(e["labels"])
            mask[k, :n] = 1
        yield ids, lab, mask


# --- 2. The training job on a T4 ---------------------------------------------
@app.function(image=image, gpu="T4", timeout=3600, retries=modal.Retries(max_retries=2),
              volumes={"/root/.cache/huggingface": hf_cache, "/models": models})
def train(train_rows: list[dict], val_rows: list[dict], epochs: int, run: str,
          lr: float = 2e-4, batch_size: int = 16, rank: int = 16) -> dict:
    import os

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    start = time.perf_counter()
    ckpt_dir = f"/models/{run}/checkpoints"
    os.makedirs(ckpt_dir, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float32).to("cuda")

    # Resume from the last finished epoch if this job was preempted and restarted.
    done = sorted(int(d.split("_")[1]) for d in os.listdir(ckpt_dir) if d.startswith("epoch_"))
    if done:
        model = PeftModel.from_pretrained(base, f"{ckpt_dir}/epoch_{done[-1]}", is_trainable=True)
        history = json.load(open(f"{ckpt_dir}/epoch_{done[-1]}/history.json"))
        print(f"RESUMING after epoch {done[-1]}")
    else:
        config = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05,
                            target_modules="all-linear", task_type="CAUSAL_LM")
        model = get_peft_model(base, config)
        history = []
    first_epoch = done[-1] + 1 if done else 1

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    train_ex = [make_example(tok, r["text"], r["label"]) for r in train_rows]
    val_ex = [make_example(tok, r["text"], r["label"]) for r in val_rows]
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    scaler = torch.amp.GradScaler("cuda")
    steps_per_epoch = math.ceil(len(train_ex) / batch_size)

    def val_loss():
        model.eval()
        losses = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for ids, lab, mask in batches(val_ex, 8, tok.pad_token_id):  # small: avoids out-of-memory
                out = model(input_ids=ids.cuda(), attention_mask=mask.cuda(), labels=lab.cuda())
                losses.append(out.loss.item())
        model.train()
        return sum(losses) / len(losses)

    if not history:
        history.append({"epoch": 0, "train_loss": None, "val_loss": round(val_loss(), 4)})
        print(f"before training: val_loss {history[0]['val_loss']}")

    model.train()
    for epoch in range(first_epoch, epochs + 1):
        losses = []
        for step, (ids, lab, mask) in enumerate(
                batches(train_ex, batch_size, tok.pad_token_id, shuffle_seed=epoch), start=1):
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(input_ids=ids.cuda(), attention_mask=mask.cuda(), labels=lab.cuda())
            optimizer.zero_grad()
            scaler.scale(out.loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(out.loss.item())
            if step % 25 == 0 or step == steps_per_epoch:
                print(f"epoch {epoch} step {step}/{steps_per_epoch} train_loss {sum(losses[-25:]) / len(losses[-25:]):.4f}")
        history.append({"epoch": epoch, "train_loss": round(sum(losses) / len(losses), 4),
                        "val_loss": round(val_loss(), 4)})
        print(f"END epoch {epoch}: {history[-1]}")
        # Checkpoint: save the adapter and the history so a restart resumes here.
        model.save_pretrained(f"{ckpt_dir}/epoch_{epoch}")
        json.dump(history, open(f"{ckpt_dir}/epoch_{epoch}/history.json", "w"))
        models.commit()

    # Adapter size (the small add-on file).
    adapter_file = f"{ckpt_dir}/epoch_{epochs}/adapter_model.safetensors"
    adapter_mb = os.path.getsize(adapter_file) / 1e6

    # Merge the add-on into the base weights and save a normal model folder.
    merged = model.merge_and_unload().to(torch.float16)
    merged.save_pretrained(f"/models/{run}/merged")
    tok.save_pretrained(f"/models/{run}/merged")
    models.commit()

    return {"history": history, "trainable_params": trainable, "total_params": total,
            "adapter_mb": round(adapter_mb, 1), "seconds": round(time.perf_counter() - start, 1),
            "merged_path": f"/models/{run}/merged"}


# --- 3. Runs on your Mac: send the flashcards, print the report --------------
@app.local_entrypoint()
def main(n_train: int = 64, epochs: int = 1, run: str = "dry", train_file: str = "data/train.jsonl"):
    import task

    train_rows = task.read_jsonl(train_file)[:n_train]
    print(f"flashcards from {train_file}")
    val_rows = task.read_jsonl("data/val.jsonl")
    print(f"training run '{run}': {len(train_rows)} cards x {epochs} epoch(s), val {len(val_rows)}")
    r = train.remote(train_rows, val_rows, epochs, run)
    print("\nLOSS HISTORY (lower = better)")
    for h in r["history"]:
        print(f"  epoch {h['epoch']}: train {h['train_loss']}  val {h['val_loss']}")
    share = r["trainable_params"] / r["total_params"]
    print(f"\ntrainable params   {r['trainable_params']:,} of {r['total_params']:,} ({share:.2%})")
    print(f"adapter size       {r['adapter_mb']} MB")
    print(f"job seconds        {r['seconds']}  (≈ ${r['seconds'] * 0.59 / 3600:.4f} on a T4)")
    print(f"merged model       {r['merged_path']} on volume fde-models")
