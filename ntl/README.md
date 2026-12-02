# NTL authorship SFT (Halo entry, ft-hf)

Post-train Qwen/Qwen3-4B-Instruct-2507 (LoRA r64) to answer which of 18 frontier LLMs wrote a
passage (Kaggle "Name That LLM").

## Files
- `prep.py` — build the SFT rows (chat messages: system asks for the author, user is the passage,
  assistant is the model id) from a corpus directory of `*.jsonl` with `text` + `label` fields.
  Writes `train.jsonl` (capped 8k/label, host rows x5) and `labels.json` (the 18 label strings).
- `ntl_eval.py` — one-command eval: scores the 18 label strings by log-likelihood of the shared
  prompt (KV-cache form, deterministic) and reports balanced accuracy on a fixed eval set
  (`--data`, default `data/halo/ntl_eval.jsonl`: 539 held-fold + 1,800 fixed train split = 2,339 rows).
  `--model` is the base, `--adapter` the LoRA; without `--adapter` it measures the base.
- `cfg/q4b_ntl_sft.yaml` — the entry recipe (H1): LoRA r64/alpha128 on 7 projections, 32 rows/step,
  4,643 steps, cosine, 1e-4. Trained with `whitehalo launch sft ntl/cfg/q4b_ntl_sft.yaml --mount <data>:/data/halo`.
- `cfg/q14b_ntl_qlora.yaml` — H2: same data/recipe on Qwen3-14B, NF4 nested quant.
- `cfg/tiny_sft.yaml` — 20-step smoke test.

## Measured (2026-12-01/02, RTX 5090 train, RTX 4090 eval, 3 seeds identical)
- H1 final: base BA 0.0534 -> ours 0.5767 (all 2,339 rows); held fold 0.0574 -> 0.5747.
- H2 final: all 0.6066 / held 0.5969 (second point, bigger base, same data).

## Eval
    python ntl/ntl_eval.py --model Qwen/Qwen3-4B-Instruct-2507 --adapter gomyway/ntl-qwen3-4b-halo-sft --seed 0
