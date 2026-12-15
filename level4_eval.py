"""Score a model on the test set, on a T4. Model 1 by default; any merged model by path.

Run on 20 rows first:   .venv/bin/modal run level4_eval.py --n 20
Then the full exam:     .venv/bin/modal run level4_eval.py --n 291
Change batch size:      .venv/bin/modal run level4_eval.py --n 291 --batch-size 1
Model 2:                .venv/bin/modal run level4_eval.py --n 291 --model /models/model2/merged --name model2
"""

import json
import statistics
import time

import modal

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
T4_PER_HOUR = 0.59  # from prices.json, verified 2026-11-27

app = modal.App("fde-level4")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.15.0", "transformers==5.24.1", "accelerate==1.16.0")
    .add_local_python_source("task", "labels")
)
cache = modal.Volume.from_name("fde-hf-cache", create_if_missing=True)
models = modal.Volume.from_name("fde-models", create_if_missing=True)


# --- 1. The model on the GPU (same settings as Level 2) ---------------------
@app.cls(image=image, gpu="T4",
         volumes={"/root/.cache/huggingface": cache, "/models": models},
         scaledown_window=60, max_containers=1, timeout=900)
class Model:
    model_path: str = modal.parameter(default=MODEL_ID)  # Hugging Face id or a folder on the volume

    @modal.enter()
    def load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(self.model_path, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(self.model_path, dtype=torch.float16).to("cuda")

    @modal.method()
    def classify_batch(self, texts: list[str], batch_size: int = 16) -> dict:
        """Answer many messages, `batch_size` at a time. Returns raw replies and GPU time."""
        import torch

        import task
        from labels import LABELS

        replies, new_tokens, batch_times = [], 0, []
        start = time.perf_counter()
        for i in range(0, len(texts), batch_size):
            chunk = texts[i:i + batch_size]
            prompts = [
                self.tok.apply_chat_template(task.build_messages(t, LABELS),
                                             tokenize=False, add_generation_prompt=True)
                for t in chunk
            ]
            enc = self.tok(prompts, return_tensors="pt", padding=True).to("cuda")
            t0 = time.perf_counter()
            with torch.no_grad():
                out = self.model.generate(**enc, max_new_tokens=12, do_sample=False,
                                          pad_token_id=self.tok.pad_token_id)
            batch_times.append(time.perf_counter() - t0)
            for row in out[:, enc["input_ids"].shape[1]:]:
                replies.append(self.tok.decode(row, skip_special_tokens=True))
                new_tokens += int((row != self.tok.pad_token_id).sum())
        return {
            "replies": replies,
            "gpu_seconds": time.perf_counter() - start,
            "new_tokens": new_tokens,
            "seconds_per_batch_median": statistics.median(batch_times),
        }


# --- 2. The exam, run from your Mac -----------------------------------------
@app.local_entrypoint()
def main(n: int = 20, batch_size: int = 16, model: str = MODEL_ID, name: str = "model1"):
    import task
    from labels import LABELS

    rows = task.read_jsonl("data/test.jsonl")[:n]
    wall_start = time.perf_counter()
    out = Model(model_path=model).classify_batch.remote([r["text"] for r in rows], batch_size)
    wall = time.perf_counter() - wall_start

    # Mark the answers with the shared parser and metric (same for every model).
    preds = [task.parse_label(reply, LABELS) for reply in out["replies"]]
    score = task.accuracy(preds, [r["label"] for r in rows])

    # Save every answer so we can read the mistakes in step 4.
    path = f"data/preds_{name}_n{n}_b{batch_size}.jsonl"
    task.write_jsonl(path, [
        {"text": r["text"], "gold": r["label"], "reply": reply, "pred": p}
        for r, reply, p in zip(rows, out["replies"], preds)
    ])

    gpu_s = out["gpu_seconds"]
    per_1000 = gpu_s / n * 1000 * T4_PER_HOUR / 3600
    print(f"\n{name} · {n} test rows · batch size {batch_size}")
    print(f"  accuracy             {score['accuracy']:.1%}  ({round(score['accuracy'] * n)}/{n})")
    print(f"  unparsed             {score['unparsed']}")
    print(f"  GPU seconds          {gpu_s:.2f}  (median per batch {out['seconds_per_batch_median']:.2f})")
    print(f"  wall seconds (Mac)   {wall:.2f}  (includes cold start)")
    print(f"  tokens per second    {out['new_tokens'] / gpu_s:.0f}  (generated)")
    print(f"  $ per 1,000 requests ${per_1000:.4f}  (GPU busy time only, 100% utilisation)")
    print(f"  saved answers        {path}")
