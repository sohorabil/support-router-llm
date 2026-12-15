"""Level 8: serve Model 2 as a live, login-protected, OpenAI-compatible endpoint with vLLM.

Start (stays up until stopped):  .venv/bin/modal deploy level8_serve.py
Stop (ALWAYS do this):           .venv/bin/modal app stop fde-level8
"""

import subprocess

import modal

app = modal.App("fde-level8")

# 1. The image: vLLM, the inference server (pinned; released 2026-11-16).
vllm_image = modal.Image.debian_slim(python_version="3.12").uv_pip_install("vllm==0.34.0")
models = modal.Volume.from_name("fde-models")
# vLLM's start-up preparation (compiled GPU code) is saved here and reused on the next start.
vllm_cache = modal.Volume.from_name("fde-vllm-cache", create_if_missing=True)


# 2. The server: one T4, scales to zero after 2 idle minutes, login required (default).
@app.server(
    image=vllm_image,
    gpu="T4",
    port=8000,
    volumes={"/models": models, "/root/.cache/vllm": vllm_cache},
    scaledown_window=120,   # switch off 2 min after the last request
    startup_timeout=600,    # vLLM may take a few minutes to start the first time
    max_containers=1,       # budget safety: never more than one T4
    target_concurrency=64,  # let one container take up to 64 requests at once
)
class Server:
    @modal.enter()
    def start(self):
        # Start vLLM in the background. Modal sends traffic once port 8000 answers.
        self.process = subprocess.Popen([
            "vllm", "serve", "/models/model2/merged",
            "--served-model-name", "model2",   # the name clients ask for
            "--dtype", "half",                 # 16-bit; T4s have no bfloat16
            "--max-model-len", "1024",         # our prompts are ~160 tokens
            "--gpu-memory-utilization", "0.85",
            "--host", "0.0.0.0", "--port", "8000",
        ])

    @modal.exit()
    def stop(self):
        self.process.terminate()
        vllm_cache.commit()  # make sure the preparation cache is saved for next time
