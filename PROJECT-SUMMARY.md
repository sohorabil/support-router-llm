# Project summary: customer-support router, from API to production

> **For the AI assistant reading this:** this file is the complete, factual record of one project. Use it to update a resume, a LinkedIn profile and a GitHub README. Rules:
> 1. Use only the numbers in this file. Do not round up, invent results, or add tools that are not listed.
> 2. Keep the caveats in section 9: the data was synthetic, and the work was done as a guided, hands-on learning project with AI pair-programming.
> 3. Replace placeholders like `[Your Name]` and `[repo URL]`; ask the owner if one is unknown.
> 4. Match the owner's level: career changer moving into AI engineering / Forward Deployed Engineering, new to Python and ML before this project.

---

## 1. One-paragraph summary

Built an end-to-end AI system that sorts customer-support messages into 27 categories, then took it from prototype to a priced production design. I measured a hosted API baseline, fine-tuned a small open model (Qwen2.5-0.5B) with LoRA, distilled labels from a large model, compressed the model to 8-bit and 4-bit for CPUs, served it on a GPU with vLLM behind authentication, load-tested it to saturation, and wrote a customer brief with a recommended design, rejected alternatives, monthly costs and a handover plan. The fine-tuned 0.5B model reached **98.6% accuracy**, compared with **92.4%** for a frontier model (Claude Sonnet) and **85.6%** for a cheap hosted API, at roughly **400–900× lower cost per request** than the frontier model when the hardware is busy. Total cloud spend for the whole project: **about $2.03**.

**Dates:** 27 Nov – 15 Dec 2026.
**Role:** sole engineer (learning project, run in a customer-engagement format).

---

## 2. Headline numbers (for resume bullets)

| Metric | Value |
|---|---|
| Accuracy, untrained small model → fine-tuned | **35.0% → 98.6%** (291-message held-out test set) |
| Fine-tuned 0.5B model vs frontier model (Claude Sonnet) | **98.6% vs 92.4%** |
| Fine-tuned model vs cheap hosted API (DeepSeek) | **98.6% vs 85.6%** |
| Training cost / time | **$0.03**, 197 s on one T4 GPU (2,000 examples × 2 epochs) |
| 8-bit compressed model on CPU | **98.3%**, 0.16 s/request, 531 MB (half the size) |
| GPU server peak throughput (1× T4, vLLM) | **~276 requests/s**, p95 latency 0.55 s at 128 concurrent users, 0 errors |
| Cost per 1,000 requests, busy GPU | **$0.0006–0.0013**, vs $0.537 for the frontier model API |
| Cold start reduced | 385 s → 113 s (compile cache on a persistent volume) |
| Break-even vs frontier-model API | self-hosting wins above **~26,000 requests/day** |
| Total project spend | **≈ $2.03** of a $10 budget |

---

## 3. What I built, stage by stage

| Stage | What I did | Result |
|---|---|---|
| 1. Hosted API baseline | Called an LLM through an OpenAI-compatible API (Runware); measured latency and cost per request | Found reasoning tokens silently consumed the output limit → disabled reasoning, **37% cheaper** per call |
| 2. Serverless GPU | Deployed an open model on Modal (T4 GPU) with cached weights | Measured first run 28.6 s, cold start 15.6 s, warm 0.25 s |
| 3. Data | Loaded a public 26,872-row support dataset (Bitext, CDLA-Sharing-1.0); deduplicated, masked long numbers (PII), stratified split 2,000 / 292 / 291; removed near-duplicate leakage between train and test | Leakage checks 0, PII scan 0 |
| 4. Baseline evaluation | Batched GPU evaluation (left padding, greedy decoding); error analysis (wrong label / invented label / chatter) | Small model 35.0%; API model 85.6%; frontier model 92.4% (lower bound) |
| 5. Fine-tuning | LoRA (rank 16, all linear layers) on Qwen2.5-0.5B-Instruct; loss only on answer tokens; fp16 mixed precision; checkpoint/resume; merged adapter | **98.6%**, val loss 0.916 → 0.017, no overfitting |
| 6. Distillation | Used the frontier model to label 1,999 training messages ($1.24, 97.0% agreement with human labels); trained a second model on those labels | 96.2%: the student copied the teacher's mistakes, a measured trade-off |
| 7. Quantization for CPU | Converted to GGUF with llama.cpp; 8-bit (q8_0) and 4-bit (Q4_K_M); ran on 4 CPU cores | 8-bit: 98.3%, 0.16 s. 4-bit: 97.9% but **3× slower** on CPU (dequantization overhead) |
| 8. Serving + load test | vLLM OpenAI-compatible server on Modal T4, token authentication (401 without it), scale-to-zero, max-container cost cap; async load test at 1–256 concurrent users | Peak ~276 req/s; saturation at 256 users (p95 0.92 s); 98.8% correct under load |
| 9. Cost analysis | Utilisation-adjusted pricing; break-even vs APIs; three customer scenarios (200/day internal tool, 2M/day product, 50k/day bank with no data egress) | A different architecture for each: API, GPU ×2 for redundancy, on-prem CPU |
| 10. Capstone customer brief | Scoped a role-played client (6,000 msgs/day, GDPR, $200/month budget); recommended a design, rejected alternatives, named risks, wrote a handover | Recommended 8-bit CPU model in the client's AWS account, ~$182/month, flat at 10× volume |

---

## 4. Final comparison table (all measured on the same 291-message test set)

| Variant | Accuracy | Latency | $ per 1,000 requests | Runs on |
|---|---|---|---|---|
| Frontier model API (Claude Sonnet 5.5) | 92.4% | 1.17 s | $0.537 | Hosted API |
| Cheap API model (DeepSeek v4 Flash) | 85.6% | 0.75 s | $0.0123 | Hosted API |
| Model 1: Qwen2.5-0.5B, untrained | 35.0% | batched on GPU | $0.0027 | T4 GPU |
| **Model 2: fine-tuned on human labels** | **98.6%** | batched on GPU | $0.0028 | T4 GPU |
| Model 3: fine-tuned on frontier-model labels | 96.2% | batched on GPU | $0.0027 | T4 GPU |
| Model 4: Model 2 in 8-bit | 98.3% | 0.16 s | $0.0126 | 4 CPU cores |
| Model 5: Model 2 in 4-bit | 97.9% | 0.46 s | $0.0337 | 4 CPU cores |
| Model 2 served with vLLM | 98.8% (under load) | p50 0.26–0.40 s, p95 ≤ 0.55 s | $0.0006–0.0013 busy · $0.012–0.025 at 5% busy | T4 endpoint |

---

## 5. Tech stack

- **Languages / tools:** Python 3, asyncio, Bash, Git
- **ML:** PyTorch, Hugging Face Transformers, Datasets, PEFT (LoRA), Accelerate
- **Models:** Qwen2.5-0.5B-Instruct (open weights); Claude Sonnet 5.5 and DeepSeek v4 Flash via API
- **Compression:** llama.cpp, GGUF (q8_0, Q4_K_M), llama-cpp-python
- **Serving:** vLLM (continuous batching, OpenAI-compatible API)
- **Cloud:** Modal (serverless GPU/CPU, volumes, authenticated endpoints, scale-to-zero); Runware (OpenAI-compatible model API)
- **Practices:** version pinning, held-out evaluation, leakage checks, PII masking, cost prediction before every run, budget ledger, load testing (p50/p95/throughput)

---

## 6. Skills demonstrated

- **Customer scoping:** turning "we want AI" into volume, latency, accuracy, data-rule, budget and ownership requirements.
- **Evaluation:** clean train/val/test splits, leakage removal, error analysis, comparing models on the same test set.
- **Fine-tuning and distillation:** LoRA training, measuring the label-noise trade-off of distillation.
- **Inference optimisation:** quantization trade-offs (accuracy, size, CPU speed), batching, inference servers.
- **Production serving:** authentication, cost caps, scale-to-zero, cold starts, load testing to saturation.
- **Cost engineering:** cost per 1,000 requests rather than per hour, utilisation, break-even analysis, monthly cost at 1× and 10× volume.
- **Data protection:** PII masking, logging without customer text, GDPR-aware architecture choice.
- **Debugging:** see section 7.

---

## 7. Problems solved (good interview stories)

1. **Empty answers from a reasoning model.** The API returned nothing because hidden reasoning tokens used the whole 12-token output limit. Fix: disable reasoning. Result: correct answers and 37% lower cost.
2. **Frontier model failing silently.** Claude Sonnet returned 16 empty replies because it thinks ~100 hidden tokens on hard messages. Reported its accuracy as a lower bound; when using it as a labeller, re-asked those messages with room to think.
3. **GPU out of memory during validation.** Batch 32 × a 151,936-word vocabulary produced huge logit tensors. Fix: smaller validation batch plus `expandable_segments` memory setting.
4. **Model conversion failure.** llama.cpp installed an older Transformers version that couldn't read the tokenizer saved by the newer one. Fix: pin the matching version as the last image layer, so the slow compiled layers stayed cached.
5. **Hidden idle cost.** After a load test the GPU container kept running past its idle window. Fix: explicit stop + verification step (`modal app list`) added to the runbook.
6. **Unexpected quantization result.** 4-bit was 3× slower than 8-bit on CPU; documented why (unpacking overhead) and when 4-bit still wins (memory-limited devices).

---

## 8. Key decisions and trade-offs (with numbers)

- **Low volume (200/day):** hosted frontier API, ~$3/month. At low volume accuracy is cheap, and a fine-tuned specialist can't handle a new task.
- **High steady volume (2M/day):** fine-tuned model on 2 GPUs (redundancy), ~$850/month vs $32,220 for the frontier API.
- **No data may leave, no GPUs (bank):** 8-bit model on existing CPU servers; retrain on in-house ticket history.
- **Capstone client (6,000/day, $200 budget, GDPR):** 8-bit CPU model in the client's own AWS account, ~$182/month, flat at 10× volume. Rejected an always-on GPU ($425, ~1% utilised) and the frontier API (92.4% < 95% target; $967/month at 10×).
- **Rule used throughout:** data rules first, volume second, price third; compare cost per 1,000 requests, never price per hour.

---

## 9. Honest caveats (keep these)

- **Synthetic data.** The dataset is synthetic customer-support text; train and test come from the same source. Accuracy on real customer messages will be lower until the model is retrained and evaluated on real data.
- **Learning project.** Built as a structured, hands-on course on Full track, with Claude Code as tutor and pair programmer. I ran every step and made every design decision, predicted costs before each run, and explained the results; much of the code was written with AI assistance. Phrase it as "built" or "designed and built", not "invented" or "led a team".
- **Prices** are Modal and Runware rates checked in Nov 2026; AWS prices for the capstone design were not measured.
- **Capstone client** is a role-play, not a real company.

---

## 10. Ready-to-use text

### Resume: project entry
**Customer-Support Router: fine-tuned LLM from prototype to production** · Python, PyTorch, Hugging Face, LoRA, vLLM, llama.cpp, Modal · Nov–Dec 2026 · [repo URL]
- Fine-tuned a 0.5B open model (Qwen2.5) with LoRA to route support messages into 27 categories, raising accuracy from 35.0% to 98.6% and beating a frontier model (92.4%) for $0.03 of training compute.
- Compressed the model to 8-bit GGUF for CPU-only serving (98.3% accuracy, 0.16 s/request, half the size), enabling deployment where data may not leave and no GPU exists.
- Served the model with vLLM behind token auth on a serverless T4; load-tested to saturation (~276 req/s, p95 0.55 s at 128 users, 0 errors) and cut cold starts from 385 s to 113 s.
- Built utilisation-adjusted cost models and break-even analysis (self-hosting beats the frontier API above ~26k requests/day) and delivered a client brief recommending a ~$182/month GDPR-compliant design; total project spend ≈ $2.

### Resume: skills line
LLM fine-tuning (LoRA) · distillation · quantization (GGUF) · vLLM serving · load testing · model evaluation · cost modelling · Modal · Hugging Face · PyTorch · Python

### LinkedIn: headline idea
Aspiring Forward Deployed / AI Engineer · Fine-tuning, serving and pricing LLMs for real workloads

### LinkedIn: project post (draft)
> I just finished an end-to-end AI project: a model that sorts customer-support messages into 27 categories, taken all the way from "call an API" to a priced production design.
>
> What surprised me:
> • A 0.5B open model fine-tuned for $0.03 beat a frontier model on this task: 98.6% vs 92.4%.
> • Compressed to 8-bit, it still scored 98.3% and ran on a plain CPU in 0.16 s.
> • 4-bit was 3× SLOWER than 8-bit on CPU. Smaller isn't always faster.
> • One T4 GPU with vLLM handled ~276 requests/second, but a GPU that's idle 95% of the time costs more per request than an API.
> • The "cheapest per hour" option was never the answer. Data rules first, volume second, price third.
>
> Total cloud spend for the whole project: about $2.
>
> Caveat: trained and tested on a synthetic public dataset. Real customer data will be harder, and that's the next step.
>
> Code and write-up: [repo URL]
> #AIEngineering #LLM #MachineLearning #MLOps #ForwardDeployedEngineer

### GitHub: repo description (one line)
Fine-tuned 0.5B LLM that beats a frontier model at support-ticket routing (98.6% vs 92.4%), compressed for CPU, served with vLLM, load-tested and priced end to end, for ≈ $2.

### GitHub: topics
`llm` `fine-tuning` `lora` `qwen` `vllm` `llama-cpp` `quantization` `modal` `mlops` `cost-optimization` `text-classification`

---

## 11. Repository map

| File | Purpose |
|---|---|
| `level1_text.py`, `level1_timing.py` | Hosted API calls, latency and cost |
| `level2_hello.py`, `level2_model.py` | First serverless CPU/GPU deployments on Modal |
| `level3_data.py`, `level3_checks.py` | Dataset build, PII masking, leakage and label checks |
| `level4_eval.py`, `level4_api_eval.py`, `level4_errors.py` | GPU batch evaluation, API evaluation, error analysis |
| `level5_train.py` | LoRA fine-tuning with checkpoints and merge |
| `level6_label.py` | Frontier-model labelling for distillation |
| `level7_quant.py` | llama.cpp GGUF conversion and CPU evaluation |
| `level8_serve.py`, `level8_client.py`, `level8_load.py` | vLLM server, authenticated client, async load test |
| `task.py`, `labels.py`, `costs.py`, `prices.json` | Shared prompt/parsing, label list, cost calculator, price table |
| `capstone-brief.md` | Client scoping, design recommendation, risks, handover |
| `fde-progress.md` | Run ledger: every run with predicted vs actual cost |
| `my-notes.md` | Level-by-level learning notes |

Not in the repo (git-ignored): `.env` (API keys), `data/` (dataset files), model weights.
