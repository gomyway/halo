# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Best-use tracks: none
- Team lead: @gomyway
- Branch of the public fork that holds the final code: work

## What changed and why

We post-train Qwen3-4B-Instruct-2507 with Halo SFT (LoRA r64, `ntl/cfg/q4b_ntl_sft.yaml`) on a
149k-row slice of a 317k-passage corpus to answer which of 18 frontier LLMs wrote a given passage
(Kaggle "Name That LLM"). The task is a chat completion: the system asks for the author, the user
message is the passage, the assistant answer is the model id. The eval (`ntl/ntl_eval.py`) scores the
18 label strings by log-likelihood of the shared prompt and reports balanced accuracy on a fixed
2,339-row set (539 held-fold + 1,800 fixed train split). The base model answers at chance
(0.0534); the adapter answers at 0.5767.

## Result

Balanced accuracy over the 18 author labels, fraction, seed 0, 3 repeats (deterministic eval,
identical across seeds), bf16/sdpa, prompt truncated to 2,000 chars:

- base model: 0.0534 (all 2,339 rows)
- with adapter: 0.5767 (all 2,339 rows)
- held fold (539 rows): base 0.0574 -> 0.5747
- second point, same data, bigger base: Qwen3-14B QLoRA (`ntl/cfg/q14b_ntl_qlora.yaml`) final 0.6066 all / 0.5969 held

## How to reproduce

```bash
python ntl/ntl_eval.py --model Qwen/Qwen3-4B-Instruct-2507 --adapter gomyway/ntl-qwen3-4b-halo-sft --seed 0
```

1 GPU (RTX 5090 for training; eval runs on a single 4090/5090 in ~6 minutes). Training:
`whitehalo launch sft ntl/cfg/q4b_ntl_sft.yaml --mount <data>:/data/halo` (~2h10m on the 5090).

## What it builds on

- Kaggle Name That LLM competition train rows (2,699 passages, 18 labels)
- Public Kaggle NTL generation datasets, via the open pool v14/v15 (218,955 + 2,133 rows; per-source list in the dataset card)
- Our own API generations (gen5, 95,149 rows; generation code in the dataset card)
- Halo 1.3.0 (whitehalo) and Qwen/Qwen3-4B-Instruct-2507

## Limits

The adapter is a single-model entry; the 14B QLoRA point (0.6066) is measured but the 4B adapter is
the submitted checkpoint. Eval is log-likelihood argmax over the 18 labels, not sampled generation.
No partner-platform generated rows are included this sprint.

## Acknowledgment

- Rules read and accepted by: @gomyway, 2026-12-02
