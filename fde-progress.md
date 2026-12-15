# FDE course progress
Track: Full        Budget: $10.00        Spent: $1.78 (Modal $0.35 real per `modal billing summary` 2026-11-30 + ≈$0.02 est. 2026-12-02, from free credit; Runware $1.409)
Level passed: 10 of 10 (100%) · Rank: Forward Deployed Engineer · COURSE COMPLETE 2026-12-15
Final spend: Runware $1.41 + Modal metered $0.62 (Nov $0.35 + Dec $0.27, of which volumes $0.25; billed $0.00, covered by free credit/storage allowance) ≈ $2.03 of $10.00
Modal: workspace sohorabil, $30/month free credit, spending limit set to $10 (2026-11-27)
Prices: verified 2026-11-27 with `modal billing rates`
Board name: tk                Board token: (kept private)

## Resume here (saved 2026-12-02)
COURSE COMPLETE 2026-12-15. Level 10 capstone in `capstone-brief.md` (learner needed the scoping checklist; corrected latency = sorting not reply, and data rule overstated as "never out"; recommended D CPU, rejected C GPU; monitor errors/accuracy/cost; retrain when Jamie finds more errors). Open follow-ups: (1) Modal volumes (fde-hf-cache, fde-models, fde-vllm-cache): learner chose to KEEP them for a live demo (2026-12-15); ~$0.25/month storage, covered by the free allowance so far; (2) portfolio: project-kickoff skill for README/ARCHITECTURE/DECISIONS, add LICENSE, then make repo public. Nothing running on Modal.
(Level 9 PASSED 2026-12-03.) App `fde-level8` stopped (0 tasks). Check answer: "slowest 5% are angry customers, average hides them". Production checklist: learner would fix logging-without-PII first (one-way door).

### Level 9 log
- Step 1 DONE: final results table shown. Learner: never recommend Model 1 (35%). Taught "dominated": Model 5 loses to Model 4 on every column (only wins when memory is tight).
- Step 2 DONE: breakeven (165 tok/request; API model $0.0745/1M, big model $3.25/1M). T4 vs API model: self-host wins above 4.8–10.3% busy ≈ 1.1M tickets/day always-on ($14.16/day). T4 vs big model: above 0.1–0.2% busy ≈ 26,000 tickets/day.
- Step 3 DONE (field note Where to run it). Decisions: (1) 200/day internal IT → hosted API, big model (Sonnet) ~$3.22/month vs DeepSeek $0.07 (pay for accuracy at low volume; Model 2 is a shop specialist, can't route IT). Learner said "hosted api, cheap" then "sonnet". (2) 2M/day steady → Model 2 + vLLM, learner: serverless GPU, then 2 × T4 for crash redundancy ($850/month vs big model $32,220, API model $738). Taught: steady 24/7 → compare reserved GPU in customer cloud later. (3) Bank 50k/day, no data out, no GPU → learner: on-prem CPU Model 4 (2.2 h CPU work/day; 2 servers). Retraining pushback: learner proposed train inside bank or RAG. Taught: routed-ticket history = free labels; RAG is for answering, nearest-neighbour for sorting; public Banking77 trained outside, only model goes in.
- Step 4 DONE 2026-12-03 (field note The cost levers). Learner was lost on "what it costs in return" → re-explained Level 9 with builder/house story; "but" = accuracy, speed, engineer time (+ privacy for APIs). Learner thought smaller model → slower (corrected: usually faster, loses accuracy; 4-bit on CPU was the exception). Full lever table shown. Learner: scale to zero is bad for 2M/day shop (113 s wait, never idle): right. Learner Q: does max_tokens limit customer message? → No, output only; input limited by --max-model-len 1024 (~850 tokens ≈ 600 words for customer); fixes: truncate / bigger window / summarise.

### Level 8 log
- Done so far: field notes "Inference servers and batching", "Latency percentiles and throughput" posted. Proxy token `fde-course` in .env (MODAL_PROXY_TOKEN_ID/SECRET, never printed). Unauthenticated request → 401. Cold start #1 385 s, #2 165 s (cache filled during #2; gain likely image already on worker). Warm 0.31 s.
- Load sweep (1 T4, 192 req each): 1u p50 0.311 p95 0.401 3.1 req/s $0.0536/1k · 4u 0.322/0.384 12.2 $0.0134 · 16u 0.332/0.433 45.2 $0.0036 · 64u 0.374/0.632 131.1 $0.00125. 0 errors, 98.4% correct.
- Step 3 extension DONE 2026-12-02 (learner guessed shorter cold start + level off: both right): cold start #3 113 s. 64u p50 0.262 p95 0.496 205.4 req/s · 128u 0.400/0.547 276.4 req/s (peak) · 256u 0.706/0.920 241.8 req/s (saturated). 0 errors, 98.8%. Run-to-run variation at 64u (131 vs 205) → quote a range: 130–275 req/s per T4, add a GPU before ~128 concurrent users. level8_load.py LEVELS now [64,128,256], 256 req. App stopped right after.
- Step 4 DONE 2026-12-02: field note Utilisation. 165 tok/request. $/1,000 req at 100/30/5% busy: cautious 130 req/s $0.0013/$0.0042/$0.0252; peak 276 req/s $0.0006/$0.0020/$0.0119 (vs API model $0.0123, big model $0.537). 1,000 tickets/day: T4 scale-to-zero $424.80/month (never sleeps: avg gap 86 s < 120 s window; 25% cold starts; ~0.01% utilisation) vs API $0.37/month, big model $16.11/month. Learner predicted API cheaper at low volume: right.
- LESSON: after the load test the container was STILL running well past the 120 s idle window; `modal app stop fde-level8 --yes` was needed. Always verify with `modal app list`. Volumes also bill ($0.03 so far).
- Next: step 4 field note "Utilisation" then `costs.py tokens` at 100/30/5% utilisation; step 5 production checklist; step 6 stop app. Code: level8_serve.py, level8_client.py, level8_load.py.
- Level 7 done: GGUF files on volume fde-models at /models/gguf/ (model2-f16 994 MB, model4-q8_0 531 MB, model5-q4_k_m 398 MB). CPU 4c/8GB exam: Model 4 98.3% 0.159 s $0.0126/1,000; Model 5 97.9% 0.460 s $0.0337/1,000 (4-bit slower than 8-bit on CPU). Code: level7_quant.py (llama.cpp b12250, llama-cpp-python 0.3.38, transformers 5.24.1 last layer to fix tokenizer mismatch). Image build took 9 min (slow PyPI mirror) but is cached now.
- Optional idea not done: run Model 4 locally on the M4 Mac (free) via `modal volume get fde-models gguf/model4-q8_0.gguf`.
- Level 6 done: big model (Sonnet) labelled 1,999 train msgs ($1.24; 97.0% agree with humans; 105 needed max_tokens 256). `data/train_bigmodel.jsonl`. Model 3 = `/models/model3/merged` (val loss 0.034), exam 96.2% (280/291), copies big model's confusions (check/get_invoice, track_order/delivery_period). Model 2 (98.6%) is the best model → convert Model 2 in Level 7 (Models 4/5).
- Learner's concern: "our goal is our own model". Clarified: big model used once for labels; Model 3 is ours and runs with no API. Fully in-house alternative: self-host an open big model (e.g. Qwen2.5-7B) as labeller.
- Level 5 done: Model 2 = `/models/model2/merged` on volume `fde-models` (LoRA r16 all-linear, 2,000 cards × 2 epochs, lr 2e-4, 197 s, $0.032). Val loss 0.916 → 0.037 → 0.017 (no overfitting). Exam 98.6% (287/291), 0 unparsed. Caveat: train and test from the same synthetic source; real client data will score lower.
- Training code `level5_train.py` (`--n-train --epochs --run`); val batch 8 + expandable_segments fixed an out-of-memory crash. Eval: `level4_eval.py --model /models/<run>/merged --name <name>`.
- Big model reference (Level 6 "big model" candidate): Claude Sonnet 5.5 via Runware, 92.4% lower bound, rejects `temperature`, thinks ~100 hidden tokens on hard messages (empty replies at max_tokens 12). `level1_text.classify(model=...)` drops rejected settings automatically. DeepSeek (85.6%) is the cheap labelling option.
- Level 4 results: Model 1 35.0% (102/291, 43 unparsed; 77% of mistakes wrong label, 22% invented labels close to real names, default answer `contact_customer_service`, 8 labels never answered). API model 85.6% (249/291, 0 unparsed, $0.0123/1,000).
- Eval code: `level4_eval.py` (Modal T4, batch 16, `--n`, `--batch-size`), `level4_api_eval.py`, `level4_errors.py <preds file>`. Reuse for Model 2.
- Step 5 (CPU run) skipped by choice; do it properly in Level 7.
- Learner chose not to pursue prompt fixes yet; free-fix ideas noted: exact-copy instruction, few-shot, snap to nearest label, constrained output.
- Data ready (Level 3): data/train.jsonl 2,000 · data/val.jsonl 292 · data/test.jsonl 291 · data/labels.json 27 labels (= labels.py). Built by level3_data.py (masks 6+ digit numbers, drops val/test near-copies of train); checked by level3_checks.py (all overlap 0, no PII).
- Data lives on the Mac only; Level 4 on Modal must upload data/ (e.g. add_local_dir) or pass rows as arguments.
- Model names: Model 1 = Qwen2.5-0.5B untouched (see memory). Model 1 answered `complaint` and invented `check_delivery_period` on the 2 test messages.
- Level 2 timings: first call ever 28.64 s (load 18.54 s), cold start 15.56 s (load 5.21 s), warm 0.25 s (GPU 0.11 s).
- Pinned image works on T4: torch 2.15.0, transformers 5.24.1, accelerate 1.16.0. Volume `fde-hf-cache` holds Qwen2.5-0.5B.
- Hosted API in use: Runware `deepseek-v4-flash` via OpenAI client (`level1_text.py`), with `reasoning_effort="none"` (reasoning wasted all max_tokens and added ~79 hidden prompt tokens). `includeCost` is NOT accepted on the OpenAI-compatible route (400); compute cost from tokens.
- Keep OpenAI / Anthropic keys in mind as Level 6 teacher candidates.

## Ledger
| # | Level | What ran | Hardware | Predicted | Actual |
|---|---|---|---|---|---|
| 1 | 1 | 1 image, FLUX.1 schnell 1024², Runware | Runware (per image) | $0.0013 | $0.0019 |
| 2 | 1 | 1 text req, deepseek-v4-flash, reasoning on (empty reply) | Runware (per token) | $0.000014 | $0.00002 |
| 3 | 1 | 1 text req, deepseek-v4-flash, reasoning off → get_refund | Runware (per token) | $0.000014 | $0.0000125 |
| 4 | 1 | 10 timed text reqs, deepseek-v4-flash | Runware (per token) | $0.000125 | $0.000122 |
| 5 | 2 | hello function, 6 s total, cached base image | Modal CPU | $0.0001 | <$0.01 (billing summary $0.00) |
| 6 | 2 | Model 1 first run: build 20 s + T4 ~35 s, 2 msgs | Modal T4 | $0.03–0.04 | ≈$0.006 est. (billing summary still $0.00) |
| 7 | 2 | Model 1 cold start (weights cached), 2 msgs | Modal T4 | $0.005 | ≈$0.003 est. |
| 8 | 4 | Model 1 eval, 20 test rows, batch 16 | Modal T4 | $0.0049 | ≈$0.0036 est. (22 s) |
| 9 | 4 | Model 1 eval, 291 test rows, batch 16 | Modal T4 | $0.006 | ≈$0.0029 est. (18 s) |
| 10 | 4 | API model eval, 291 test rows | Runware (per token) | $0.0036 | $0.0036 |
| 11 | 5 | Big model (Claude Sonnet 5.5) eval, 291 rows + 5 test calls | Runware (per token) | $0.10 | $0.159 (Claude counts 233 prompt tokens vs 156) |
| 12 | 5 | LoRA dry run, 64 cards × 1 epoch (1st attempt out-of-memory, retry ok) | Modal T4 | $0.015 | ≈$0.015 est. (~90 s billed incl. failed attempt) |
| 13 | 5 | LoRA real run → Model 2: 2,000 cards × 2 epochs | Modal T4 | $0.0295 | $0.0322 (197 s job) |
| 14 | 5 | Model 2 eval, 291 test rows, batch 16 | Modal T4 | $0.004 | ≈$0.005 est. (31 s) |
| 15 | 6 | Big model (Sonnet) labels 2,000 train msgs (105 retried with room) | Runware (per token) | $1.21 | $1.244 |
| 16 | 6 | LoRA → Model 3: 1,999 big-model cards × 2 epochs | Modal T4 | $0.032 | $0.0307 (187 s job) |
| 17 | 6 | Model 3 eval, 291 test rows, batch 16 | Modal T4 | $0.005 | ≈$0.003 est. (18 s) |
| 18 | 7 | CPU image build (9 min, slow PyPI mirror) + convert FAILED (transformers 4 vs 5 tokenizer mismatch) | Modal CPU 4c/8GB | $0.05 | ≤$0.045 est. (if build is billed) |
| 19 | 7 | Convert retry: f16 / q8_0 / Q4_K_M GGUF (41 s job, 74 s wall) | Modal CPU 4c/8GB | $0.017 | ≈$0.005 est. |
| 20 | 7 | Models 4+5 CPU exam, 20 rows (2 machines) | Modal CPU 4c/8GB | $0.013 | ≈$0.003 est. |
| 21 | 7 | Models 4+5 CPU exam, 291 rows (2 machines) | Modal CPU 4c/8GB | $0.023 | ≈$0.015 est. |
| 22 | 8 | vLLM deploy + first cold start (385 s) + 2 test calls + 2 min idle | Modal T4 | $0.08 | ≈$0.083 est. |
| 23 | 8 | Cold start #2 (165 s) + load sweep 1/4/16/64 users × 192 req + 2 min idle | Modal T4 | $0.11 | ≈$0.062 est. |
| 24 | 8 | Cold start #3 (113 s, vLLM cache) + sweep 64/128/256 users × 256 req, stopped right after | Modal T4 | $0.05 | ≈$0.02 est. |

## Results table (filled from Level 4 on)
| Variant | Accuracy | Latency p50 | Tokens/s | $ per 1,000 requests | Runs on |
|---|---|---|---|---|---|
| Big model (Claude Sonnet 5.5, Runware, max_tokens 12) | 92.4% (269/291) lower bound; 16 empty (hidden thinking ran out of room), 6 wrong | 1.17 s | — | $0.537 | Runware |
| API model (deepseek-v4-flash, Runware, reasoning off) | 85.6% (249/291), 0 unparsed | 0.75 s | — | $0.0123 | Runware |
| Model 2 served (vLLM 0.34.0, 1 T4, login, scale to zero) | 98.8% (load test) | 0.26–0.40 s (p95 0.50–0.55 s up to 128 users) | ~45,000 at peak | $0.0006–0.0013 at 100% busy · $0.012–0.025 at 5% | Modal T4 endpoint |
| Model 4 (Model 2 → GGUF 8-bit q8_0, 531 MB, llama-cpp-python) | 98.3% (286/291), 0 unparsed | 0.159 s | — | $0.0126 (100% busy) | Modal CPU 4 cores |
| Model 5 (Model 2 → GGUF 4-bit Q4_K_M, 398 MB) | 97.9% (285/291), 0 unparsed | 0.460 s | — | $0.0337 (100% busy) | Modal CPU 4 cores |
| Model 3 (Model 1 + LoRA r16 on 1,999 big-model labels × 2 epochs) | 96.2% (280/291), 0 unparsed | 0.22 s per batch on GPU | 209 | $0.0027 (100% busy) | Modal T4 |
| Model 2 (Model 1 + LoRA r16, 2,000 cards × 2 epochs, batch 16) | 98.6% (287/291), 0 unparsed | 0.22 s per batch on GPU | 204 | $0.0028 (100% busy) | Modal T4 |
| Model 1 (Qwen2.5-0.5B untouched, batch 16) | 35.0% (102/291), 43 unparsed | 0.22 s per batch on GPU | 217 | $0.0027 (100% busy) | Modal T4 |
