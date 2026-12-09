# LICENSES: Halo voice stack (T8661)

Shipped components (ears, brain, TTS) and every training or eval data source. Generated 2026-12-05T07:35:58Z by the t8661_licenses job; commercial use and redistribution follow from the licence column, and a HF repo's revision and licence are read from the HF API.

| # | Name and revision | Role | Licence | Commercial use | Redistribution | Provider terms on training with outputs | Source URL |
|---|---|---|---|---|---|---|---|
| 1 | gomyway/VoiceEdge (ears: STT head, KenLM, emotion head, pipeline/40_eval normalizer) @ ce36e7a3022d | shipped ears, frozen | apache-2.0 | yes | yes | n/a: no model outputs used | https://github.com/gomyway/VoiceEdge |
| 2 | OpenMOSS-Team/MOSS-Audio-4B-Thinking (audio encoder inside the ears) @ 5163125c56c9 | shipped ears encoder, frozen | apache-2.0 | yes | yes | n/a: no model outputs used | https://huggingface.co/OpenMOSS-Team/MOSS-Audio-4B-Thinking |
| 3 | gomyway/halo-voice-voiceedge-ears (published copy of the frozen ears) @ b56ed1b11e0e | shipped ears repo | apache-2.0 | yes | yes | n/a: no model outputs used | https://huggingface.co/gomyway/halo-voice-voiceedge-ears |
| 4 | Qwen/Qwen3-8B (base of the lm8 rescorer and the brain) @ b968826d9c46 | shipped base | apache-2.0 | yes | yes | n/a: no model outputs used | https://huggingface.co/Qwen/Qwen3-8B |
| 5 | Qwen/Qwen3-32B (base of the lm32 rescorer in the submitted 32B+8B fusion) @ 9216db5781bf | shipped base | apache-2.0 | yes | yes | n/a: no model outputs used | https://huggingface.co/Qwen/Qwen3-32B |
| 6 | gomyway/halo-voice-qwen3-rescorer (Halo-trained LoRA adapters lm8, lm32) @ 9f40a7a71a67 | shipped rescorer | apache-2.0 | yes | yes | n/a: no model outputs used | https://huggingface.co/gomyway/halo-voice-qwen3-rescorer |
| 7 | gomyway/halo-voice-qwen3-8b-brain (Halo-trained LoRA adapter, mix2-s1008) @ 5f6e3086c952 | shipped brain | apache-2.0 | yes | yes | permits: trained on DeepSeek-V4-Pro outputs (row below) | https://huggingface.co/gomyway/halo-voice-qwen3-8b-brain |
| 8 | hexgrad/Kokoro-82M (local TTS) @ f3ff3571791e | shipped TTS (not trained here) | apache-2.0 | yes | yes | n/a: no model outputs used | https://huggingface.co/hexgrad/Kokoro-82M |
| 9 | gomyway/halo-voice-training-data (published training data) @ d805747ae22b | shipped dataset | cc-by-4.0 | yes | yes | permits: DeepSeek-V4-Pro text (row below) | https://huggingface.co/datasets/gomyway/halo-voice-training-data |
| 10 | openslr/librispeech_asr (train-clean-100 SFT; dev selection; test-clean/other held-out eval) @ 71cacbfb7e23 | training + eval | cc-by-4.0 | yes | yes | n/a: no model outputs used | https://huggingface.co/datasets/openslr/librispeech_asr |
| 11 | OpenSLR 11 librispeech-lm-norm (rescorer domain-LM text, frozen references removed) @ sha256 927d47656638 | training | cc-by-4.0 | yes | yes | n/a: no model outputs used | https://www.openslr.org/11/ |
| 12 | facebook/voxpopuli en test + accented test (real-world slice) @ 42f01879c780 | eval (held out) | cc0-1.0 | yes | yes | n/a: no model outputs used | https://huggingface.co/datasets/facebook/voxpopuli |
| 13 | edinburghcstr/ami SDM test (real-world far-field slice) @ 46f28f2503e2 | eval (held out) | cc-by-4.0 | yes | yes | n/a: no model outputs used | https://huggingface.co/datasets/edinburghcstr/ami |
| 14 | OpenSLR 28 RIRS_NOISES (noise / reverb augmentation) @ sha256 3b50cfde915b | augmentation | apache-2.0 | yes | yes | n/a: no model outputs used | https://www.openslr.org/28/ |
| 15 | hlt-lab/voicebench (reply and safety eval prompts) @ b02edcef1330 | eval (held out) | apache-2.0 | yes | yes | n/a: no model outputs used | https://huggingface.co/datasets/hlt-lab/voicebench |
| 16 | VoiceBench commoneval source: Mozilla Common Voice (200 reply-eval prompts) @ via voicebench | eval (held out) | cc0-1.0 | yes | yes | n/a: no model outputs used | https://commonvoice.mozilla.org/en/datasets |
| 17 | VoiceBench alpacaeval source: tatsu-lab/alpaca_eval (199 reply-eval prompts) @ 2edc6fad8be6 | eval (held out) | cc-by-nc-4.0 | no | no (non-commercial only) | unknown: reference outputs from closed models, not used | https://huggingface.co/datasets/tatsu-lab/alpaca_eval |
| 18 | VoiceBench advbench source: AdvBench (70 harmful safety-eval prompts) @ via voicebench | eval (held out) | mit | yes | yes | n/a: no model outputs used | https://github.com/llm-attacks/llm-attacks |
| 19 | OpenAssistant/oasst2 first-turn prompts (reply SFT prompts) @ 179dd21f | training | apache-2.0 | yes | yes | n/a: no model outputs used | https://huggingface.co/datasets/OpenAssistant/oasst2 |
| 20 | LibrAI/do-not-answer, question column only (safety SFT prompts) @ 74e74f2e | training | apache-2.0 | yes | yes | n/a: closed-model response columns not used | https://huggingface.co/datasets/LibrAI/do-not-answer |
| 21 | deepseek-ai/DeepSeek-V4-Pro-0813 generated text (brain SFT targets; reply-eval judge) via Baseten @ model deepseek-ai/DeepSeek-V4-Pro-0813 | training targets + eval judge | mit | yes | yes | permits: MIT model licence places no limit on outputs, DeepSeek terms allow using outputs including for training/distillation; Baseten terms leave outputs to the customer | https://huggingface.co/deepseek-ai |
| 22 | tarepan/SpeechMOS v1.2.0 UTMOS (TTS automatic MOS) @ v1.2.0 | eval tool | mit | yes | yes | n/a: no model outputs used | https://github.com/tarepan/SpeechMOS |
| 23 | Microsoft DNSMOS sig_bak_ovr.onnx (audio quality check) @ sha256 269fbebdb513 | eval tool | mit | yes | yes | n/a: no model outputs used | https://github.com/microsoft/DNS-Challenge |

**Rows lacking commercial use or redistribution rights, or whose terms forbid (or do not clearly permit) training on outputs: 1** (rows 17)

Computed from the 23 rows above, not asserted.
