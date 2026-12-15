# Capstone: support-message router for a 40-person online retailer

*Level 10 of the FDE course. The customer is a role-play; every number below comes from my own measurements in Levels 1–9.*

## 1. Scoping: questions asked and requirements

**Customer's opening request:** "We get about 6,000 support messages a day and it is growing. We want AI to sort them and it must not cost much. Some messages contain addresses and order numbers. Can you have something for us next week?"

**Questions I asked**
1. When do messages peak?
2. What are your operating hours?
3. Do you have physical servers in house?
4. Must customer data stay inside?
5. How fast must a customer get a reply?
6. Is anything (AI or person) making mistakes today?
7. How much do you want to spend per month?
8. Who will look after this after I hand it over?
9. Do you have old messages that are already sorted?

**Requirements**

| Requirement | Value | Why it matters for the design |
|---|---|---|
| Volume | 6,000 messages/day, growing; peaks 2× (Monday mornings), 3× (Black Friday, December). Arrive 24/7; team works 8 a.m.–8 p.m. Mon–Sat | Below the ~26,000/day breakeven against the big model at today's volume; must plan for growth |
| Latency | Sorting within ~1 minute. (A human replies within 4 hours; the AI only sorts) | No sub-second need: cold starts and CPU are acceptable |
| Accuracy | ≥ 95% (Jamie, the person sorting today, gets ~1 in 20 wrong) | Must at least match today's human |
| Data rules | GDPR (UK + Germany customers). OK: AWS and Zendesk (existing contracts). Avoid new vendors. Messages must never be used to train someone else's AI. Messages contain addresses and order numbers (PII) | Prefer running inside their own AWS account; no PII in logs |
| Budget | ≤ $200/month ideal, $500/month maximum (today: Jamie's time ≈ $3,500/month) | Rules out an always-on GPU ($425); the big model fits today ($97) but not after growth ($967 at 10×) |
| Owner | Sam: one developer, Python + AWS, no AI experience, a few hours a week | Design must be simple to run, deploy and roll back |
| Training data | ~20 tags; 2 years of tickets already tagged by Jamie in Zendesk | Free labels: train our own model on their categories |
| Infrastructure | No servers in house; website on AWS; tickets in Zendesk | Cloud only |

## 2. Recommended design and rejected alternatives

Monthly volume: 6,000/day × 30 = 180,000 messages. All accuracy and latency figures are my own measurements (291-message test set, Levels 4–8). Machine prices are Modal's; an equivalent CPU machine in the customer's AWS account must be priced before signing.

| Option | Accuracy | Latency | Cost/month today | At 10× volume | Data rule |
|---|---|---|---|---|---|
| **D. Our model, 8-bit, on a 4-core CPU, always on (RECOMMENDED)** | 98.3% | 0.16 s | **$182** | $182 (1 machine) / $365 (2, for redundancy) | ✅ runs in their AWS account |
| C. Our model on a T4 GPU, always on (rejected) | 98.6% | ~0.3 s | $425 | $425 | ✅ |
| A. Big model API, Claude Sonnet (rejected) | 92.4% | 1.2 s | $97 | $967 | ⚠️ new vendor |
| B. Cheap API model, DeepSeek (rejected) | 85.6% | 0.75 s | $2 | $22 | ⚠️ new vendor |

**Recommended: D.** A small model (Qwen2.5-0.5B), fine-tuned on the customer's own tagged tickets, compressed to 8-bit, running on one ordinary CPU machine inside their AWS account.
- Cheapest option that meets every requirement: within the $200 budget, above 95% on our test, data stays with an existing vendor.
- Cost does not grow with volume: at 10× (60,000/day) the CPU does ~2.7 h of work a day; add a second machine for redundancy ($365).
- Speed is far inside the 1-minute requirement.
- Simple for Sam: one machine, one model file, no GPU.

**Rejected: C (GPU).** Over budget ($425), and at 6,000/day the GPU would be ~1% busy (one message every ~14 s, so scale-to-zero never switches it off). Revisit if live chat (sub-second) is added or volume passes ~1 million/day.

**Also rejected: A (big model API).** In budget today but below the 95% target, a new vendor (data rule), and cost scales with volume ($967 at 10×).

**Risks**
1. **Their tags are not our labels.** The 98.3% was measured on our 27 shop intents. The model must be retrained on Jamie's ~20 tags from Zendesk and re-tested on held-out tickets before go-live. Until then, accuracy on their data is unknown.
2. **Real messages are messier than our synthetic test set.** Expect lower accuracy; send low-confidence messages to a human queue.
3. **PII**: messages contain addresses and order numbers. Logs must record only label, latency and errors, never message text.
4. **Label drift**: new products or policies create new kinds of messages; accuracy will slowly fall without retraining.

## 3. Handover (for Sam)

**What is running.** One CPU machine (4 cores, 8 GB) in your AWS account runs a small AI model (one 531 MB file). Zendesk sends each new ticket's text to it; it answers with one of your ~20 tags in under a second; Zendesk applies the tag and routes the ticket. If the model's answer is not one of your tags, the ticket goes to the **general queue** for a human.

**Plan for "next week" (pilot, not full launch)**
1. Export Jamie's tagged tickets from Zendesk (2 years). Mask long numbers; split into train / test.
2. Retrain the model on your tags (a few minutes on one rented GPU in your AWS account; under $1). Compress to 8-bit.
3. Test on held-out tickets. Go further only if ≥ 95%.
4. **Shadow mode for 1–2 weeks:** the AI suggests a tag, Jamie still sorts, and we compare. Switch on automatic routing only when it matches Jamie ≥ 95% of the time.

**Deploy a new model version**
1. Copy the new file next to the old one, never over it: `models/router-v2.gguf`.
2. Point `models/current` at it and restart the service.
3. Send 5 test tickets; check the tags.

**Roll back (1 minute)**
Point `models/current` back at the previous file (`router-v1.gguf`) and restart. Old versions are never deleted.

**Monitor (once a day, 5 minutes)**
| Check | Healthy | Act when |
|---|---|---|
| Error rate (failed or untagged requests) | < 1% | > 1%: check the machine is up, restart |
| Jamie's spot-check: 50 tickets/day | ≥ 95% correct | < 95% for 2 weeks: retrain |
| Zendesk reassignment rate (tickets moved to another team) | at or below today's level | rising for a week: investigate, likely retrain |
| AWS budget alert | under $200/month | alert fires: check for extra machines left running |
| Logs | label, time, errors only | any message text in logs: fix immediately (GDPR) |

**Cost per month**
| | Today (6,000/day) | 10× (60,000/day) |
|---|---|---|
| CPU machine(s) | ~$182 (1) | ~$182 (1) or ~$365 (2 for redundancy) |
| Retraining | < $1 per retrain | < $1 per retrain |
| Compared with | Jamie's sorting time ≈ $3,500 | big model API ≈ $967 |
*(Measured at Modal prices; confirm the equivalent AWS instance price.)*

**When to retrain**
- Jamie's spot-check below 95% for 2 weeks in a row, or
- the reassignment rate keeps rising, or
- a new tag, product or policy is added,
- otherwise every 3 months on the latest tickets Jamie tagged.

**Never**
- Never put customer message text in logs.
- Never send tickets to a new outside AI service without checking with your lawyer (GDPR, contract).
- Never overwrite the previous model file.

**Who to call.** The FDE (me) for the first month after go-live; after that this page and Sam.
