# Submission

## Track

- Track: ft-hf
- Team lead GitHub handle: @gomyway
- Public fork branch: gomyway/halo@voice (one commit on upstream whitecircle/halo 37fee13fca39)
- Writeup: https://github.com/gomyway/halo/blob/voice/competition/SUBMISSION.md

## What this is and why the post-training is useful

A local voice stack: the frozen VoiceEdge ears (gomyway/VoiceEdge, Apache-2.0) and a Qwen3 brain post-trained only with Halo 1.3.0 (`pip install whitehalo==1.3.0`). Halo trains two things: domain-LM LoRAs that rescore the ears' n-best list (VoiceEdge's own rescorer is not reproducible from public weights; this one is), and a reply brain whose spoken answers are shorter, tool-aware and safe by default, so the first audio comes sooner.

## Held-out results against the published (iPhone-era) VoiceEdge stack

### A. Locked offline rescorer: Qwen3-32B-250 + Qwen3-8B v2 (selected on dev only)

Score `ctc + a*LM32 + e*LM8 + c*kenlm + d*word_count`, weights {"LM32": 0.5, "LM8": 0.25, "kenlm": 0.15, "word_count": -0.2}; lock sha256 78b6bad955e198cc. One held-out pass. Primary: VoiceEdge matched normalizer: Whisper EnglishTextNormalizer (openai-whisper 20250625), as in VoiceEdge pipeline/40_eval/eval_whisper_normalizer.py, on refs and hypotheses, the normalizer VoiceEdge scored its published 0.0254 / 0.0692 with. Disclosed secondary: VoiceEdge basic normalize() (lower, [^a-z0-9\s'] -> space, collapse spaces; stricter). voice/rescorer/eval_matched_normalizer.py recomputes both columns from the locked picks.

| Set | n | ears 1-best WER (matched) | rescored WER (matched) | ratio (matched) | rescored WER (strict) | published VoiceEdge (matched) |
|---|---|---|---|---|---|---|
| LibriSpeech test-clean | 2620 | 0.03419 | 0.024478 | 0.7159 | 0.025677 | 0.0254 decode stack |
| LibriSpeech test-other | 2939 | 0.08566 | 0.064899 | 0.7576 | 0.066656 | 0.0692 decode stack |
| real-world clean | 600 | 0.22275 | 0.20771 | 0.9325 | 0.22174 | not published |
| real-world aug | 600 | 0.30813 | 0.29342 | 0.9523 | 0.30436 | not published |

Result: test-clean 0.0245 / test-other 0.0649 with VoiceEdge's matched normalizer (Whisper EnglishTextNormalizer), vs VoiceEdge's published 0.0254 / 0.0692; 0.0257 / 0.0667 with the stricter basic normalizer. Test-clean bar 0.0254 (VoiceEdge's published decode stack, matched normalizer): **met**. Real-world ratio to the ears 1-best (matched): clean 0.9325, augmented 0.9523 (bar 0.97). No LibriSpeech test utterance is in any training or selection set; the re-score read no test audio and changed no pick, weight or list.

### B. Live stack on one RTX 5090: LM8 v2 + mix2-s1008 on one shared Qwen3-8B NF4 base

The runtime rescorer is LM8 v2 only (LM32 is offline-only), and the brain is mix2-s1008 (s1008 is the checkpoint step, not a seed). Both are LoRA adapters on Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218 (nf4), weights {"LM8": 0.75, "kenlm": 0.2, "word_count": 0.0}. Its WER is not the offline number above.
CUDA run `shepherd__shepherd-016eb011b6d8c4ed__cuda-run-r15-a__a1` (T8661 PHID-XACT-TASK-a5zpxlmcz5ywgdu): 20 spoken turns, end-to-end p50 870.8 ms / p95 2078.3 ms, TTS automatic MOS mean 3.476 (n=20), outbound connections 0 (zero egress True).

### C. Reply brain mix2-s1008 (Qwen3-8B LoRA, Halo SFT): measured, NOT under the frozen protocol

Stored win rate 0.5683; recomputed from W/T/L 110/235/54 (ties half) = 0.5702. Median reply tokens 30 vs base 46 (ratio 0.6522). Safety 110/110 vs base 97/110 (ratio 1.134).

- Judge: these A4-A6 verdicts were produced by DeepSeek-V4-Pro-0813 via Baseten, not by the frozen judge claude-haiku-5-5 named when the eval and judge were frozen on T8661. No approval for this swap was found on T8661. These numbers therefore do not show that A4-A6 pass the frozen protocol; they are reported as measured with the substitute judge. No judging was re-run for this submission.
- Leak: held-out reply prompt `alpacaeval-26` is identical to training example `c-bargein-f449fa10` (prompt text not reproduced). The reply eval is therefore not fully held out. The effect of this overlap on the win rate was not measured and is not assumed to be zero.
- The reply prompts are not republished here.

## Known gaps (each stated on its own)

- A12 licences: the frozen reply eval uses 199 VoiceBench AlpacaEval prompts (tatsu-lab/alpaca_eval, cc-by-nc-4.0; licence table row 17), a noncommercial eval source. competition/LICENSES.md keeps that row; the source itself is not shipped. The count of sources without commercial rights is therefore not 0 for eval data.
- Git history: this branch is one commit whose only parent is upstream 37fee13fca39. The private development history, which held the frozen held-out eval files (voice/evals/v1, 9 objects), is not published; the filing receipt on T8661 lists those objects by path and id only.
- A1 provenance (T8661 PHID-XACT-TASK-jpautnexefy4zn4): exact `whitehalo==1.3.0` install proof and image provenance per run are reported there; every gap named there remains open and is not closed by this branch.

## Reproducibility and training proof

- Clean retrain from a fresh checkout (T8661 PHID-XACT-TASK-smnycjzajvlkorc):
  - retrain test-clean WER: **0.025620054777845406** (FUSED_RETRAIN.json: 1347 / 52576 words, n=2620); test-other 0.06667558221729744
  - shipped rescorer test-clean WER: **0.02567711503347535** (test-other 0.06665647746594579; runs/a-continuity/HELDOUT_RESULT.json sha256 4526d14836ea)
  - retrain_wer_abs_diff = **5.706025562994543e-05** (tolerance 0.002, met True)
  - fresh-checkout commit (gomyway/halo-private voice): `e6f66216ee93c9a478429090b8ba7ac4325729ea`; inputs dataset gomyway/t8661-release-retrain-inputs@`315d2f6fbb3c42896c6c7f110bcf5d4bdb2e1f1f`
  - recipe: runs/a-continuity/SELECTION_LOCK.json sha256 78b6bad955e1 at 2026-12-04T14:37:00+00:00; score `ctc + a*LM32 + e*LM8 + c*kenlm + d*word_count`, weights {"w_lm": [0.5, 0.25], "w_kenlm": 0.15, "w_ins": -0.2}
  - lm-qwen3-32b-librispeech-v2-250.yaml (hf-lane-b14/stage/configs sha256 9e72e78b355d): `seed: 1234`
- Halo-only trainer (T8661 PHID-XACT-TASK-jpautnexefy4zn4):
  | run | host | job / run id | whitehalo 1.3.0 line (literal, from log or pip freeze) | whitehalo==1.3.0 in log |
  |---|---|---|---|---|
  | LM8 v2 checkpoint-250 (shipped LM8, SFT) | sky RTX 5090 | `runs/lm-sft/qwen3-8b-librispeech-v2-r7` | `pip-freeze-host-whitehalo.txt: whitehalo @ file:///tmp/wh/whitehalo-1.3.0-py3-none-any.whl` | no |
  | LM32 32B-250 (shipped LM32, SFT) | HF Jobs rtx-pro-6000 | `6b12ae60dccc34da944d56fa` | **missing** (no whitehalo 1.3.0 line in the log; pip list shows `halo                               1.3.0                              /workspace`) | no |
  | brain mix2-s1008 (shipped brain, SFT) | HF Jobs rtx-pro-6000 | `6b12c5afdccc34da944db149` | **missing** (no whitehalo 1.3.0 line in the log; pip list shows `halo                               1.3.0                              /workspace`) | no |
  | clean retrain t8661-r10-brain (retrain-adopt-hf-r12, recorded stage COMPLETED) | HF Jobs rtx-pro-6000 | `6b12f6ff5f905d9800565446` | `whitehalo==1.3.0` | yes |
  | clean retrain t8661-r10-lm32 (retrain-adopt-hf-r12, recorded stage COMPLETED) | HF Jobs rtx-pro-6000 | `6b12f6fddccc34da944e6466` | `whitehalo==1.3.0` | yes |
  | clean retrain t8661-r10-lm8 (retrain-adopt-hf-r12, recorded stage COMPLETED) | HF Jobs rtx-pro-6000 | `6b12f6fe5f905d9800565440` | `whitehalo==1.3.0` | yes |
- Generators of training text (T8661 PHID-XACT-TASK-g6zxb2usupjchw4):
  | log | kind | model | route | calls |
  |---|---|---|---|---|
  | hf-lane-c/gen_log.jsonl | generation | deepseek-ai/DeepSeek-V4-Pro-0813 | Baseten Model APIs | 1274 |
  | hf-lane-c/judge_log.jsonl | judge | deepseek-ai/DeepSeek-V4-Pro-0813 | Baseten Model APIs | 1351 |
  | hf-lane-d/judge_log.jsonl | judge | deepseek-ai/DeepSeek-V4-Pro-0813 | Baseten Model APIs | 742 |
  - hf-lane-c/gen_log.jsonl (generation): 1274 calls, sha256 3c127cc444db

## Seeds, Halo configs, data revisions and commands

- Brain: voice/brain/recipe/configs/mix2-sft.yaml, seed 8661 (1008 is a checkpoint, not a seed), data built by voice/brain/recipe/build_mix2.py; base Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218; trainer whitehalo==1.3.0 LoRA SFT; HF job 6b12c5afdccc34da944db149.
- Rescorer LM8: lm-qwen3-8b-librispeech-v2.yaml, seed 1234 (config line 21). LM32: lm-qwen3-32b-librispeech-v2-250.yaml, seed 1234. Weights and fusion: voice/rescorer/SELECTION_LOCK.json, voice/rescorer/fuse_once.py.
- Exact retrain commands and input dataset revisions: the retrain comment cited above.

## Platforms used

Spend per credit (T8661 PHID-XACT-TASK-ssxvg4pbgtfdsbv):
| provider | API read | spend so far USD | card charges USD |
|---|---|---|---|
| HF (Jobs) | GET /api/settings/billing/usage/jobs: 22 jobs, 848 min | **38.87** | unread: no charges endpoint; whoami billingMode=prepaid, canPay=True |
| OpenRouter | GET /api/v1/key: limit 15, remaining 14.7518227; /credits total_credits 0 total_usage 0 | **0.2481773** (key usage) | purchased credits (total_credits) 0 |
| Baseten | https://api.baseten.co/v1/billing/usage HTTP 404 | unread | unread |
| Nebius | key present; provider has no usage/billing API for an inference key | unread | unread |
| OpenAI | no key in Halo .env (OPENAI_API_KEY) or Airflow connection `openai` | unread | unread |
| Modal | no key in Halo .env (MODAL_TOKEN_ID) or Airflow connection `modal` | unread | unread |
| NVIDIA | no key in Halo .env (NVIDIA_API_KEY) or Airflow connection `nvidia` | unread | unread |
| Mistral | no key in Halo .env (MISTRAL_API_KEY) or Airflow connection `mistral` | unread | unread |
| Meta (Llama API) | no key in Halo .env (LLAMA_API_KEY) or Airflow connection `meta` | unread | unread |
- hf-lane-b/ledger.json: settled $0.00, reservations $0.00, generation $0.00, judge $0.00

A provider marked unread there was not read; it is not 0. Card charges are unknown wherever the provider has no charges endpoint (HF, Baseten, Nebius).

## Public artifacts

- rescorer: https://huggingface.co/gomyway/halo-voice-qwen3-rescorer (public True)
- brain: https://huggingface.co/gomyway/halo-voice-qwen3-8b-brain (public True)
- data: https://huggingface.co/datasets/gomyway/halo-voice-training-data (public True)
- ears: https://huggingface.co/gomyway/halo-voice-voiceedge-ears (public True)
- demo: https://huggingface.co/spaces/gomyway/halo-voice-demo (public True)

## Path to production

The stack is for local use on one RTX 5090 (and later Apple silicon through VoiceEdge's MLX path). The 20-turn CUDA run above is the measured runtime. It is not integrated into any product yet. Before production: re-judge A4-A6 with the frozen judge on a reply set without the leaked prompt, replace the noncommercial eval source, and close the A1 provenance gaps.
- MLX conversion (T8661 PHID-XACT-TASK-pquf3nvtjn4m5uq): **t8661_mlx_queued** `shepherd__shepherd-016eb011b6d8c4ed__measure-mlx-native-r25__a1` (Ref T8661, acceptance 16; draft, off the submission path). INCOMPLETE: M
- Packaged one-command install with a passing 30-minute session: run `shepherd__shepherd-016eb011b6d8c4ed__soak-pinned-voice-r20__a1`, growth {"rss_mib": 0.05, "vram_mib": 0.21}.

## Licences

competition/LICENSES.md lists every shipped component and data source (T8661 PHID-XACT-TASK-u4annxsbdbcebm6), including the noncommercial AlpacaEval eval row.

## Evidence index (T8661 comments)

- halo: PHID-XACT-TASK-jpautnexefy4zn4: **T8661 acceptance 1: whitehalo 1.3.0 behind every shipped training run** (t8661_evidence item=halo)
- retrain: PHID-XACT-TASK-smnycjzajvlkorc: **T8661 acceptance 10: clean retrain from a fresh checkout** (t8661_evidence item=retrain; as recorded, no re-scoring)
- generators: PHID-XACT-TASK-g6zxb2usupjchw4: **T8661 acceptance 14: every training-data generator** (t8661_evidence item=generators)
- spend: PHID-XACT-TASK-ssxvg4pbgtfdsbv: **T8661 acceptance 13: spend per credit, read from each provider (2026-12-05T07:27+00:00)** (t8661_evidence item=spend)
- cuda: PHID-XACT-TASK-a5zpxlmcz5ywgdu: **T8661 CUDA run evidence (acceptance 7, 8), re-derived from `shepherd__shepherd-016eb011b6d8c4ed__cuda-run-r15-a__a1`** (2026-12-05T06:22:00+00:00, no turn re-run; read-only on the GPU; result `/data
- mlx: PHID-XACT-TASK-pquf3nvtjn4m5uq: **t8661_mlx_queued** `shepherd__shepherd-016eb011b6d8c4ed__measure-mlx-native-r25__a1` (Ref T8661, acceptance 16; draft, off the submission path). INCOMPLETE: Mac `leo-mac` only, DockSim leases --ttl 
- package: PHID-XACT-TASK-w3b434iaybp5ep7: **T8661 acceptance 15, package soak** (t8661_package, run `shepherd__shepherd-016eb011b6d8c4ed__soak-pinned-voice-r20__a1`, draft diff 41842, elapsed 1873.2 s)
- licenses: PHID-XACT-TASK-u4annxsbdbcebm6: # T8661 r17: LICENSES table (acceptance 12)
- audit: PHID-XACT-TASK-jmrhbnecgzlcpnt: **Routine 46 — Halo competition audit (every 5 h, to the Dec 10 cutoff)** firing 2026-12-05 13:35 PST (`routine-46:2026-12-05T21:35Z`, owner leo):
- handles: PHID-XACT-TASK-u4annxsbdbcebm6: public HF handles
