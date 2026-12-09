# T8661 sprint rescorer-sft-r7 a1 — result draft (redacted; no secrets, no personal data)

## Result (measured on the held-out sets, 2026-12-03 23:03Z)
Model: Qwen3-8B domain LM trained with Halo SFT (whitehalo 1.3.0), LoRA r16, 250 steps, seed 1234, on OpenSLR 11
librispeech-lm-norm in the ears-hypothesis text form (39.16M lines; every line equal to a dev / test /
real-world reference removed: 249 lines; 277 equal to train-clean-100 references removed).
Rescoring form (the shipped VoiceEdge recipe): ctc + 1.0 * sum of token log-probs of each hypothesis + 0.2 * kenlm,
over 64 distinct hypotheses from the frozen ears (beam 200). Weights and checkpoint chosen on dev-clean +
dev-other only (0.0249 / 0.0666) and fixed before the held-out run.

| set | n | rescorer WER | ears 1-best | ratio | target | met |
|---|---|---|---|---|---|---|
| LibriSpeech test-clean | 2,620 | 0.0264 | 0.0355 | 0.744 | at most 0.0254 | no (0.0010 above) |
| LibriSpeech test-other | 2,939 | 0.0687 | 0.0876 | 0.784 | report | |
| real-world clean | 600 | 0.2235 | 0.2358 | 0.948 | ratio at most 0.97 | yes |
| real-world augmented | 600 | 0.3041 | 0.3192 | 0.953 | ratio at most 0.97 | yes |

VoiceEdge matched normalizer (pipeline/40_eval), WER = word errors / reference words; an empty ears list counts
as all-reference errors (the frozen scorer's convention).

## Artifact hashes (sha256)
- result: runs/lm-sft/heldout/heldout.json 353ddb40ba11cb39fd05179a0b09d75e4ca537f56bf6371804eec174f18368e6
- adapter: runs/lm-sft/qwen3-8b-librispeech-v2-r7/checkpoint-250 99f92e47c47af46c9ba90724dee8321c9816646edb3755bf219db6ce51adac80
- held-out 64-lists: runs/ears_nbest_wide64/MANIFEST.sha256 abe4a70037cf0f26c46ffc4cbe752c2d66ce94360aab4d088d2edbd0202e466e
- training sample: data/librispeech-lm/train/jsonl_v2/lm_v2_8m.jsonl 8a92b50a3c977dd8abc74394ddff5c993fdcea89e8b897f5e3440fcb3627f370
- config: configs/lm-qwen3-8b-librispeech-v2.yaml 8d2e6d17f263ce28dcd2758465dbf1d73b3fdcbe9c9857c8432941d0a42288
- corpus source: librispeech-lm-norm.txt.gz 927d47656638c2ca93566640e56bcbeb2aa4ca237b8490fe1effd6e610a53c7

## What was tried, in order (all selection on dev only)
1. Qwen3-4B SFT that picks from the n-best (ears n-best + emotion tag -> transcript; LibriSpeech train-clean-100
   only): dev 0.0303 / 0.0782, worse than the shipped rescorer on the same lists (0.0288 / 0.0751). Not tested.
2. Score fusion in a different form (length-normalised log-likelihood given the list): no gain.
3. 32 distinct hypotheses: oracle 0.0207 -> 0.0169 (dev-clean).
4. The shipped form with the untrained 4B: 0.0289 / 0.0755 (8 lists), 0.0281 / 0.0726 (32 lists).
5. Domain LM v1: WORSE (0.0315). Cause: my corpus builder wrote the scoring normalizer's output (apostrophes
   stripped) as training text, a different text form from the ears hypotheses. Base loss on that text 5.0
   against 3.6 on properly formed text.
6. Domain LM v2 (text form fixed): 4B 0.0261 / 0.0686 on 32 lists. Training to 1000 steps made it worse at
   every checkpoint (0.0290 at 250 up to 0.0309 at 500).
7. 8B domain LM, same recipe: 0.0257 / 0.0680 on 32 lists; 0.0249 / 0.0666 on 64 lists. Selected.
8. Fusing the 8B and 4B domain LMs, or adding the untrained 8B or a word-count term: at most 0.0001.

## Provenance and rules
- Generated training / eval text: none. Every training target is a public human text corpus (OpenSLR 11) or
  LibriSpeech transcripts. No call to Nebius, Baseten, OpenRouter or any text model was made for data.
- Frozen evals v1 (9fb1fbb1): 8 manifests and the 1,200-file audio bundle re-verified against FROZEN.sha256.
  No held-out file was changed; the 64-lists are new decodes of the same frozen ears, kept in a new folder.
- Ears frozen throughout (same checkpoint hashes in every decode summary). The tiny SFT was not rerun.
- The held-out run was launched twice: the first crashed on a print line after scoring one list and wrote
  nothing; no held-out score was seen before the selection was fixed.
- Licence table: LICENSES.md (LibriSpeech CC BY 4.0, OpenSLR 11 CC BY 4.0, Qwen3 Apache 2.0).
- Push: commits are local on halo-voice `voice` (latest c3afd8fd and after); the gomyway credential returns
  403 on gomyway/halo-private. The owner's audit pushed up to 971bdb02 at 15:43Z. .env is gitignored.

## Needs Leo
- Write access to gomyway/halo-private for the gomyway credential (pushes fail with 403).
- A ruling on whether the rescorer goes forward at test-clean 0.0264 (target 0.0254) so reply-sft can start.
