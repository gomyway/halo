# T8661 sprint rescorer-sft-r7 a1 — spend ledger (2026-12-03 23:06Z)

| provider / resource | this sprint | cumulative (workstream, to this sprint's end) | receipts |
|---|---|---|---|
| harness (Claude, sprint bridge) | $8.48 after 25 turns (driver state.json, read 23:05Z) | $19.09 (previous sprints, PROGRESS.md 08:24Z) + this sprint | driver state.json |
| sky RTX 5090 (reserved 28 GiB) | local GPU, no charge | same | gpus.json; every training / scoring run is in PROGRESS.md with timestamps |
| Nebius | $0 (no call) | last call 07:24Z on 12-03 (previous sprint's audit); no receipt in the workspace: UNKNOWN | none |
| Baseten | $0 (no call) | the audit reports $27.02 / 24h harness-side; no receipt in the workspace: UNKNOWN | none |
| OpenRouter | $0 (no call) | no receipt in the workspace: UNKNOWN | none |
| HF | $0 this sprint (the 8B / 14B weights were already local from sprint q1) | audit reports $0.68 / 24h | none |
| OpenAI | $0 (no call) | audit reports $3.98 / 24h | none |
| Modal / NVIDIA / HF Jobs | $0 (none used) | $0 | none |
| card charges | none by me: no paid plan, no card-charge event | unknown whether other workstream components charged a card | none |

Rules kept: whitehalo==1.3.0 only (installed from the local wheel; never `pip install halo`); no paid Modal;
no card charge; every generated-text rule was trivially satisfied because no generated text was produced (all
training text is OpenSLR 11 / LibriSpeech public text).
