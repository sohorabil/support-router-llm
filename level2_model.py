"""Level 2, step 2: the student model on a T4 GPU, with its files kept on a Volume.

Run:  .venv/bin/modal run level2_model.py
"""

import time

import modal

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

app = modal.App("fde-level2")

# 1. The image: Linux + Python + the AI libraries (pinned), plus our two local files.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.15.0", "transformers==5.24.1", "accelerate==1.16.0")
    .add_local_python_source("task", "labels")
)

# 2. The volume: a cloud disk for the model files, so they download only once.
cache = modal.Volume.from_name("fde-hf-cache", create_if_missing=True)


# 3. The model server: one class, loaded once per container, on a T4.
@app.cls(
    image=image,
    gpu="T4",
    volumes={"/root/.cache/huggingface": cache},
    scaledown_window=60,   # stay up 60 s after the last request, then shut down
    max_containers=1,      # never more than one T4 at a time (budget safety)
    timeout=600,           # kill any single call that runs longer than 10 min
)
class Model:
    @modal.enter()
    def load(self):
        """Runs once when a container starts: load tokenizer and weights onto the GPU."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        start = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, dtype=torch.float16
        ).to("cuda")
        cache.commit()  # save downloaded files to the volume for next time
        self.load_seconds = round(time.perf_counter() - start, 2)
        self.gpu_name = torch.cuda.get_device_name(0)

    @modal.method()
    def generate(self, text: str) -> dict:
        """Classify one support message. Returns the label and how long it took."""
        import torch

        import task
        from labels import LABELS

        start = time.perf_counter()
        prompt = self.tokenizer.apply_chat_template(
            task.build_messages(text, LABELS), tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=12, do_sample=False)
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        raw = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return {
            "label": task.parse_label(raw, LABELS),
            "raw": raw,
            "prompt_tokens": inputs["input_ids"].shape[1],
            "new_tokens": len(new_tokens),
            "gpu_seconds": round(time.perf_counter() - start, 3),
            "load_seconds": self.load_seconds,
            "gpu": self.gpu_name,
        }


# 4. Runs on your Mac: call the model twice and time each call from the outside.
@app.local_entrypoint()
def main():
    model = Model()
    for i, text in enumerate([
        "I want my money back for the shoes I returned last week",
        "Where is my package? It was supposed to arrive yesterday",
    ], start=1):
        start = time.perf_counter()
        result = model.generate.remote(text)
        result["total_seconds_from_mac"] = round(time.perf_counter() - start, 2)
        print(f"\n--- call {i}: {text}")
        for key, value in result.items():
            print(f"  {key:24} {value}")
