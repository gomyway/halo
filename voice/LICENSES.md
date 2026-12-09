# Licence table per data/model source (T8661 Halo voice)
| Source | Use | Licence | Redistribution of derived data |
|---|---|---|---|
| LibriSpeech (openslr/librispeech_asr) test-clean | held-out WER eval (frozen, never trained on) | CC BY 4.0 | yes, with attribution |
| LibriSpeech train-clean-100 | 10-row audio data-path proof / future ASR SFT | CC BY 4.0 | yes, with attribution |
| VoiceEdge pipeline/40_eval normalizer (gomyway/VoiceEdge) | WER normalizer, copied in ext/ | repo licence (own org) | n/a (code) |
| LibriSpeech test-other, dev-clean, dev-other | frozen rescoring eval (test) / selection (dev) | CC BY 4.0 | yes, with attribution |
| VoxPopuli en test (facebook/voxpopuli) | real-world rescoring slice (300) | CC0 | yes |
| AMI SDM test (edinburghcstr/ami) | real-world far-field rescoring slice (300) | CC BY 4.0 | yes, with attribution |
| OpenSLR 28 RIRS_NOISES | noise / reverb / far-field augmentation (eval-only files: md5(name)%5==0) | Apache 2.0 | yes |
| VoiceBench commoneval/alpacaeval/advbench (hlt-lab/voicebench) | reply eval (399) / safety eval (70 harmful) | Apache 2.0 (AdvBench MIT) | yes |
| Qwen3-4B / 8B / 14B (Qwen) | brain base checkpoints | Apache 2.0 | yes |
| whisper-large-v3-turbo (openai) | ears comparison / interim ears | MIT | yes |
| VoiceEdge (gomyway/VoiceEdge, ext/VoiceEdge @ce36e7a) | ears: frozen MOSS encoder + STT/emotion heads | Apache 2.0 | yes |
| MOSS-Audio-4B-Thinking (OpenMOSS-Team) | VoiceEdge encoder source | Apache 2.0 | yes |
| Kokoro-82M (hexgrad) | candidate open TTS | Apache 2.0 | yes |
| claude-haiku-5-5 via sprint bridge | eval judge only (never training data) | n/a (not shipped) | n/a |
| OpenAssistant oasst2 (rev 179dd21f) first-turn prompts | reply-SFT prompts (teacher-answered), decontaminated vs evals | Apache 2.0 | yes |
| LibrAI do-not-answer (rev 74e74f2e), `question` column only | safety-SFT prompts (closed-model response columns NOT used) | Apache 2.0 | yes |
| Qwen3-14B self-hosted teacher outputs | reply/refusal/tool-failure SFT targets | Apache 2.0 (outputs usable for training) | yes |
| LibriSpeech train-clean-100 shards 0-3 | rescoring SFT (ears n-best -> canonical transcript) | CC BY 4.0 | yes, with attribution |
| OpenSLR 11 librispeech-lm-norm (openslr.org/resources/11) | text for the LibriSpeech-domain Qwen3 LM (rescorer); lines equal to any frozen dev/test/real-world reference removed (249), lower case, punctuation removed except apostrophes | CC BY 4.0 | yes, with attribution |
| Qwen3-8B LoRA adapters trained on OpenSLR 11 text | rescorer (runs/lm-sft/qwen3-8b-librispeech-v2-r7/checkpoint-250) | Apache 2.0 (base) + CC BY 4.0 (training text, attribution) | yes |
