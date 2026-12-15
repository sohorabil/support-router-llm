"""Level 7: shrink Model 2 for CPU (Model 4 = 8-bit, Model 5 = 4-bit) and test it on a CPU.

Step 2, convert:  .venv/bin/modal run level7_quant.py::convert
Step 3, exam:     .venv/bin/modal run level7_quant.py::exam --n 20
                  .venv/bin/modal run level7_quant.py::exam --n 291
"""

import time

import modal

LLAMA_CPP_TAG = "b12250"  # llama.cpp build from 2026-11-10 (pinned, 2+ weeks old)
CPU_CORES, MEMORY_MB = 4, 8192
CPU_PER_HOUR = CPU_CORES * 0.0473 + (MEMORY_MB / 1024) * 0.008  # prices.json, verified 2026-11-27

app = modal.App("fde-level7")
models = modal.Volume.from_name("fde-models")

# --- 1. A CPU-only image with llama.cpp's tools --------------------------------
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential", "cmake")
    .run_commands(
        f"git clone --depth 1 --branch {LLAMA_CPP_TAG} https://github.com/ggml-org/llama.cpp /llama.cpp",
        "pip install -r /llama.cpp/requirements/requirements-convert_hf_to_gguf.txt",
        # Build only the quantize tool, for a generic CPU (runs on any Modal machine).
        "cmake -S /llama.cpp -B /llama.cpp/build -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF",
        "cmake --build /llama.cpp/build --target llama-quantize -j 8",
    )
    .pip_install("llama-cpp-python==0.3.38")  # runs GGUF models from Python, on CPU
    # Model 2 was saved by transformers 5.24.1 (Level 5); llama.cpp's requirements bring 4.57.6,
    # which cannot read the newer tokenizer file. Match the version that wrote it.
    # (Last layer, so the slow compiled layers above stay cached.)
    .pip_install("transformers==5.24.1")
    .add_local_python_source("task", "labels")
)

GGUF_DIR = "/models/gguf"
FILES = {
    "model2-f16": f"{GGUF_DIR}/model2-f16.gguf",    # 16-bit, same precision as Model 2 today
    "model4-q8": f"{GGUF_DIR}/model4-q8_0.gguf",    # Model 4: 8-bit
    "model5-q4": f"{GGUF_DIR}/model5-q4_k_m.gguf",  # Model 5: 4-bit
}


# --- 2. Convert Model 2 to GGUF, then shrink it ---------------------------------
@app.function(image=image, cpu=CPU_CORES, memory=MEMORY_MB, timeout=1800, volumes={"/models": models})
def convert_job() -> dict:
    import os
    import subprocess

    os.makedirs(GGUF_DIR, exist_ok=True)
    src = "/models/model2/merged"
    start = time.perf_counter()

    def run(cmd):
        print("$", " ".join(cmd))
        subprocess.run(cmd, check=True)

    # Hugging Face folder -> one GGUF file at 16-bit, and one at 8-bit.
    run(["python", "/llama.cpp/convert_hf_to_gguf.py", src, "--outfile", FILES["model2-f16"], "--outtype", "f16"])
    run(["python", "/llama.cpp/convert_hf_to_gguf.py", src, "--outfile", FILES["model4-q8"], "--outtype", "q8_0"])
    # 16-bit GGUF -> 4-bit (Q4_K_M: a common 4-bit recipe with good quality).
    run(["/llama.cpp/build/bin/llama-quantize", FILES["model2-f16"], FILES["model5-q4"], "Q4_K_M"])
    models.commit()

    sizes = {name: round(os.path.getsize(path) / 1e6, 1) for name, path in FILES.items()}
    sizes["original HF folder (safetensors)"] = round(sum(
        os.path.getsize(os.path.join(src, f)) for f in os.listdir(src) if f.endswith(".safetensors")) / 1e6, 1)
    return {"sizes_mb": sizes, "seconds": round(time.perf_counter() - start, 1)}


@app.local_entrypoint()
def convert():
    r = convert_job.remote()
    print("\nFILE SIZES (MB)")
    for name, mb in r["sizes_mb"].items():
        print(f"  {name:34} {mb:8.1f}")
    print(f"\njob seconds {r['seconds']}  (≈ ${r['seconds'] * CPU_PER_HOUR / 3600:.4f} at ${CPU_PER_HOUR:.3f}/hour)")


# --- 3. The exam on a CPU: one GGUF model, one message at a time ----------------
@app.function(image=image, cpu=CPU_CORES, memory=MEMORY_MB, timeout=3600, volumes={"/models": models})
def exam_job(name: str, texts: list[str]) -> dict:
    from llama_cpp import Llama

    import task
    from labels import LABELS

    t0 = time.perf_counter()
    llm = Llama(model_path=FILES[name], n_ctx=512, n_threads=CPU_CORES, verbose=False)
    load = time.perf_counter() - t0

    replies, latencies = [], []
    for text in texts:
        s = time.perf_counter()
        out = llm.create_chat_completion(messages=task.build_messages(text, LABELS),
                                         max_tokens=12, temperature=0)
        latencies.append(time.perf_counter() - s)
        replies.append(out["choices"][0]["message"]["content"] or "")
    return {"replies": replies, "latencies": latencies, "load_seconds": load}


@app.local_entrypoint()
def exam(n: int = 20, which: str = "model4-q8,model5-q4"):
    import statistics

    import task
    from labels import LABELS

    rows = task.read_jsonl("data/test.jsonl")[:n]
    texts = [r["text"] for r in rows]
    names = which.split(",")
    # Both models sit the exam at the same time, on two separate CPU machines.
    calls = {name: exam_job.spawn(name, texts) for name in names}
    for name in names:
        r = calls[name].get()
        preds = [task.parse_label(x, LABELS) for x in r["replies"]]
        score = task.accuracy(preds, [row["label"] for row in rows])
        task.write_jsonl(f"data/preds_{name}_n{n}.jsonl", [
            {"text": row["text"], "gold": row["label"], "reply": x, "pred": p}
            for row, x, p in zip(rows, r["replies"], preds)])
        busy = sum(r["latencies"])
        per_1000 = busy / n * 1000 * CPU_PER_HOUR / 3600
        print(f"\n{name} · {n} test rows · CPU {CPU_CORES} cores")
        print(f"  accuracy             {score['accuracy']:.1%}  ({round(score['accuracy'] * n)}/{n})")
        print(f"  unparsed             {score['unparsed']}")
        print(f"  latency p50          {statistics.median(r['latencies']):.3f} s per message")
        print(f"  load seconds         {r['load_seconds']:.1f}")
        print(f"  CPU busy seconds     {busy:.1f}")
        print(f"  $ per 1,000 requests ${per_1000:.4f}  (CPU busy time only, at ${CPU_PER_HOUR:.3f}/hour)")
