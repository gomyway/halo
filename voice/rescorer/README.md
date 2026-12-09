# T8661 lane A: shipped transcript rescorer (final)

**Config:** `SCORER_CONFIG.json`. Previous versions are kept as `SCORER_CONFIG.json.r7` (8B alone) and `SCORER_CONFIG_14B_FUSION.json` (superseded 14B+8B dev pick).

## Score

    score = ctc + 0.5*LM32 + 0.25*LM8 + 0.15*kenlm - 0.2*word_count      (argmax over distinct hypotheses)

- `ctc` and `kenlm` are the frozen ears beam fields `ctc` and `lm`. The beam uses KenLM `ext/leo_stt/lm/lm.arpa` (sha 05bec8f4...), alpha 0.1, beta 3.0, beam 200.
- `LM32` and `LM8` are the sums of token log-probs of each hypothesis text on its own (BOS + text, no prompt), in bf16.
  - LM32: Qwen/Qwen3-32B@9216db57 + LoRA `gomyway/t8661-lane-b-qwen3-32b-250-domain-lm`@e96b9258 `adapters/32b-250/checkpoint-250`.
  - LM8: Qwen/Qwen3-8B@b968826d + LoRA `runs/lm-sft/qwen3-8b-librispeech-v2-r7/checkpoint-250` (sha 99f92e47...). A copy is in the private dataset `gomyway/t8661-lane-a-heldout-lists` under `adapters/lm8/checkpoint-250`.
- Lists: `scripts/ears_nbest.py --nbest 128 --distinct`, beam 200, frozen ears. Normalizer: VoiceEdge pipeline/40_eval form.

## Numeric form for downstream steps (CUDA on sky, retrain, MLX)

- The weights were fitted on **bf16** sums. The 32B needs about 65 GB, so it does not fit on the sky 5090 (32 GB) in bf16.
- nf4, int8 or MLX-quantized sums are a different numeric form. Re-check dev-clean and dev-other at these weights against 0.024006 and 0.064890 (`runs/ears_nbest_w128` dev lists) before trusting them, and never re-tune on test.
- Measured bf16 drift between GPUs (RTX 5090 vs RTX PRO 6000) on 256 dev rows: mean |delta lm_sum| 0.06 (LM32) and 0.22 (LM8). The pinned picks agreed on 254 of 256 rows, with identical WER.

## Results (one held-out pass, 2026-12-04 16:24Z, weights locked on dev)

| set | n | rescored WER | ears 1-best | ratio | bar |
|---|---|---|---|---|---|
| dev_clean | 2703 | 0.024006 | 0.035017 | 0.686 | (selection) |
| dev_other | 2864 | 0.064890 | 0.086264 | 0.752 | (selection) |
| test_clean | 2620 | 0.025677 | 0.035453 | 0.724 | <= 0.0254: **NOT met** |
| test_other | 2939 | 0.066656 | 0.087614 | 0.761 | - |
| realworld_clean | 600 | 0.221742 | 0.235807 | 0.9404 | ratio <= 0.97: met |
| realworld_aug | 600 | 0.304355 | 0.319183 | 0.9535 | ratio <= 0.97: met |

r7 (8B alone, 64 lists) scored 0.0264 / 0.0687 / 0.9479 / 0.9527.

Receipts: `runs/a-continuity/{SELECTION_LOCK,HELDOUT_LAUNCH,DECODE_LAUNCH,HELDOUT_RESULT}.json` and `BEST.json`.
