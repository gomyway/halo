"""Merge a LoRA adapter into Qwen/Qwen3-8B@b968826d (bf16, CPU) and save safetensors. usage: merge.py <adapter> <out>"""
import sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
REV = 'b968826d9c46dd6066d109eabc6255188de91218'
ad, out = sys.argv[1:3]
m = AutoModelForCausalLM.from_pretrained('Qwen/Qwen3-8B', revision=REV, dtype=torch.bfloat16, device_map='cpu')
m = PeftModel.from_pretrained(m, ad).merge_and_unload()
m.save_pretrained(out, safe_serialization=True, max_shard_size='5GB')
AutoTokenizer.from_pretrained('Qwen/Qwen3-8B', revision=REV).save_pretrained(out)
print('merged', out)
