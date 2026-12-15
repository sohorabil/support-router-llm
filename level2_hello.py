"""Level 2, step 1: the smallest possible Modal program, on CPU only.

Run:  .venv/bin/modal run level2_hello.py
"""

import modal

# 1. An "app" is a named group of functions that Modal runs for you.
app = modal.App("fde-level2-hello")

# 2. The software environment the function runs in (Debian Linux + Python 3.12).
image = modal.Image.debian_slim(python_version="3.12")


# 3. This function runs in Modal's cloud, not on your Mac. No `gpu=`, so CPU only.
@app.function(image=image)
def hello(name: str) -> dict:
    import os
    import platform
    import time

    return {
        "message": f"Hello {name}, from the cloud",
        "machine": platform.node(),
        "system": platform.platform(),
        "cpu_cores_visible": os.cpu_count(),
        "cloud_time": time.strftime("%H:%M:%S"),
    }


# 4. This part runs on your Mac. It calls the cloud function and prints the reply.
@app.local_entrypoint()
def main():
    import platform

    print("Running on my Mac:", platform.node())
    result = hello.remote("tk")
    for key, value in result.items():
        print(f"  {key:18} {value}")
