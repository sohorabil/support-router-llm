# Support Router LLM

**A 0.5B open model, fine-tuned for $0.03, that routes customer-support messages more accurately than a frontier model, then compressed for CPU, served with vLLM, load-tested and priced end to end.**

| | Accuracy | $ per 1,000 requests |
|---|---|---|
| Frontier model API (Claude Sonnet 5.5) | 92.4% | $0.537 |
| Cheap hosted API (DeepSeek v4 Flash) | 85.6% | $0.0123 |
| **This project: fine-tuned Qwen2.5-0.5B** | **98.6%** | **$0.0006–0.0013** (busy GPU) |

Total cloud spend for the whole project: **≈ $2.03**.

---

## The problem

A support team receives thousands of messages a day and someone has to sort each one into the right category (refund, delivery, cancel order, …: 27 in total). Frontier-model APIs can do it, but they are expensive at volume, send customer data to a third party, and are not as accurate as you would expect on a narrow task.

The question this project answers: **can a small model you own do the job better and cheaper, and where should it run?**

## What I built

```mermaid
flowchart LR
    A[Public dataset<br/>26,872 messages] --> B[Clean, mask PII,<br/>split, leakage checks]
    B --> C[Baseline eval<br/>small model 35%<br/>APIs 85.6–92.4%]
    C --> D[LoRA fine-tune<br/>Qwen2.5-0.5B<br/>98.6%]
    D --> E[Quantize to GGUF<br/>8-bit: 98.3% on CPU]
    D --> F[Serve with vLLM<br/>auth, scale-to-zero]
    F --> G[Load test<br/>~276 req/s per T4]
    E --> H[Cost analysis<br/>+ customer brief]
    G --> H
```

| Stage | What | Result |
|---|---|---|
| 1. API baseline | Called hosted LLMs through an OpenAI-compatible API; measured latency and cost | Found reasoning tokens silently used the whole output limit → disabled reasoning, 37% cheaper |
| 2. Serverless GPU | Deployed an open model on [Modal](https://modal.com) with cached weights | Cold start 15.6 s, warm 0.25 s |
| 3. Data | Bitext customer-support dataset; dedup, masked long numbers (PII), stratified 2,000 / 292 / 291 split, removed near-duplicate leakage | 0 leaks, 0 PII hits |
| 4. Evaluation | Batched GPU evaluation + error analysis (wrong / invented label / chatter) | Untrained small model: 35.0% |
| 5. Fine-tuning | LoRA r=16 on all linear layers, loss on answer tokens only, fp16, checkpoints | **98.6%**, 197 s on one T4, $0.03 |
| 6. Distillation | Frontier model labelled the training set ($1.24); trained on its labels | 96.2%: the student copied the teacher's mistakes |
| 7. Quantization | llama.cpp → GGUF 8-bit and 4-bit, run on 4 CPU cores | 8-bit 98.3% at 0.16 s; 4-bit **3× slower** on CPU |
| 8. Serving | vLLM on a T4, token auth, scale-to-zero, cost cap; async load test 1→256 users | Peak ~276 req/s, p95 0.55 s at 128 users, 0 errors |
| 9. Cost analysis | Utilisation-adjusted cost, break-even vs APIs, three customer scenarios | Self-hosting beats the frontier API above ~26,000 requests/day |
| 10. Capstone | Scoped a role-played client (6,000/day, GDPR, $200/month) | Recommended an 8-bit CPU model in their own AWS account, ~$182/month |

## Results

All variants were measured on the same 291-message held-out test set.

| Variant | Accuracy | Latency | $ per 1,000 requests | Runs on |
|---|---|---|---|---|
| Frontier model API (Claude Sonnet 5.5) | 92.4% | 1.17 s | $0.537 | Hosted API |
| Cheap API model (DeepSeek v4 Flash) | 85.6% | 0.75 s | $0.0123 | Hosted API |
| Qwen2.5-0.5B, untrained | 35.0% | batched | $0.0027 | T4 GPU |
| **Fine-tuned on human labels** | **98.6%** | batched | $0.0028 | T4 GPU |
| Fine-tuned on frontier-model labels | 96.2% | batched | $0.0027 | T4 GPU |
| Fine-tuned, 8-bit GGUF | 98.3% | 0.16 s | $0.0126 | 4 CPU cores |
| Fine-tuned, 4-bit GGUF | 97.9% | 0.46 s | $0.0337 | 4 CPU cores |
| Fine-tuned, served with vLLM | 98.8% (under load) | p50 0.26–0.40 s, p95 ≤ 0.55 s | $0.0006–0.0013 busy · $0.012–0.025 at 5% busy | T4 endpoint |

**Load test (one T4, vLLM)**

| Concurrent users | p50 | p95 | Requests/s |
|---|---|---|---|
| 1 | 0.31 s | 0.40 s | 3 |
| 16 | 0.33 s | 0.43 s | 45 |
| 64 | 0.26–0.37 s | 0.50–0.63 s | 131–205 |
| 128 | 0.40 s | 0.55 s | **276 (peak)** |
| 256 | 0.71 s | 0.92 s | 242 (saturated) |

## What I learned

- **A small specialist can beat a frontier generalist** on a narrow task, but it is only a specialist: new categories mean retraining.
- **Distillation copies the teacher's errors.** Training on frontier-model labels scored 2.4 points below training on human labels.
- **Smaller isn't always faster.** 4-bit was 3× slower than 8-bit on CPU because the weights must be unpacked before every calculation.
- **Price per 1,000 requests, never per hour.** A GPU that is idle 95% of the time costs more per request than an API.
- **Data rules first, volume second, price third.** The same model ended up in three different architectures (API, GPU, on-prem CPU) depending on the customer.
- **Always verify shutdown.** A GPU container kept running past its idle window; `modal app list` after every run is now part of the routine.

## Run it yourself

Requires Python 3.12, a [Modal](https://modal.com) account (free tier is enough) and, for the API comparisons, an OpenAI-compatible API key.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install modal openai datasets
modal setup
cp .env.example .env              # then fill in your own keys

python level3_data.py             # build train/val/test from the public dataset
python level3_checks.py           # leakage and PII checks
modal run level4_eval.py --n 291  # baseline: untrained model on a T4
modal run level5_train.py --n-train 2000 --epochs 2 --run model2   # LoRA fine-tune → /models/model2/merged
modal run level4_eval.py --n 291 --model /models/model2/merged --name model2
modal run level7_quant.py::convert   # GGUF 8-bit and 4-bit
modal deploy level8_serve.py      # vLLM endpoint (stop it afterwards!)
python level8_load.py             # load test
modal app stop fde-level8 --yes
```

Every script prints its expected cost before it spends money. `costs.py` holds the calculator and `prices.json` the price table.

## Repository map

| File | Purpose |
|---|---|
| `level1_*.py` | Hosted API calls, latency and cost |
| `level2_*.py` | First serverless CPU/GPU deployments |
| `level3_data.py`, `level3_checks.py` | Dataset build, PII masking, leakage checks |
| `level4_eval.py`, `level4_api_eval.py`, `level4_errors.py` | Evaluation and error analysis |
| `level5_train.py` | LoRA fine-tuning |
| `level6_label.py` | Frontier-model labelling for distillation |
| `level7_quant.py` | GGUF conversion and CPU evaluation |
| `level8_serve.py`, `level8_client.py`, `level8_load.py` | vLLM server, client, load test |
| `task.py`, `labels.py`, `costs.py`, `prices.json` | Shared prompt and parsing, labels, cost calculator |
| [`capstone-brief.md`](capstone-brief.md) | Client scoping, recommendation, risks, handover |
| [`PROJECT-SUMMARY.md`](PROJECT-SUMMARY.md) | Full project write-up |
| [`fde-progress.md`](fde-progress.md) | Every run with predicted vs actual cost |
| [`my-notes.md`](my-notes.md) | Level-by-level learning notes |

## Tech stack

Python · PyTorch · Hugging Face Transformers, Datasets, PEFT (LoRA) · llama.cpp / GGUF · vLLM · Modal · OpenAI-compatible APIs (Runware) · asyncio

## Caveats

- **Synthetic data.** The [Bitext](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) dataset (CDLA-Sharing-1.0) is synthetic, and train and test come from the same source. Expect lower accuracy on real customer messages until the model is retrained on them.
- **Learning project.** Built as a structured, hands-on course with Claude Code as tutor and pair programmer. I ran every experiment and made the design decisions; much of the code was written with AI assistance.
- **Prices** are Modal and Runware rates as of November 2026.

## License

[MIT](LICENSE)
