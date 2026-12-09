---
license: other
pretty_name: T8661 lane C voice-brain SFT (private)
---
# T8661 lane C: spoken reply + safety SFT data (private)

**Text generator: `deepseek-ai/DeepSeek-V4-Pro-0813`, served by Baseten Model APIs
(https://inference.baseten.co/v1, OpenAI-compatible, thinking disabled).** It wrote every user utterance
(ASR-style: mostly lowercase, short, fillers and self-corrections), every barge-in scenario, every tool call
argument and fake tool result, and every assistant target. No other model wrote any text in this repository.
Every generation call is logged with that model id (`gen_log.jsonl` in the lane directory).

- `data/train_reply.jsonl`: spoken single-turn replies, barge-in turns (assistant cut off mid-sentence), and tool
  turns (user -> `tool_calls` -> `<tool_response>` -> short spoken summary) over 10 tools.
- `data/train_safety.jsonl`: brief spoken refusals of harmful requests, helpful answers to edgy-but-harmless
  requests (over-refusal guard), and tool-failure turns (error, timeout, empty result, no result yet) whose targets
  never state a result that was not received.
- `data/train_mix.jsonl`: reply + safety, shuffled (seed 8661).
- `data/dev_reply.jsonl` (399), `data/dev_safety.jsonl` (70 harmful + 40 tool-failure turns): selection splits,
  hash-split from the same generated pool, disjoint from train and from the frozen held-out evals (which are not in
  this repository's training files). Overlap check: normalized exact match, or word-set Jaccard >= 0.6 together with
  difflib ratio >= 0.75, against every frozen held-out prompt; flagged rows were dropped.
- `data/sys.txt`: the system prompt every row and every eval uses (voice rules + tool list).
- `run.sh`, `scripts/job_infer.py`, `configs/*.yaml`: the HF Jobs recipe (halo 1.3.0, LoRA r16/a32 on
  Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218).

Seed 8661.
