"""T8661: one weight pair per score file, chosen on the dev mean (dev-clean + dev-other WER / 2). Dev files only.
Usage: python scripts/devmean_table.py <lm_rescore json> [...]"""
import json
import sys

for p in sys.argv[1:]:
    d = json.load(open(p))
    g = {}
    for s in ("dev_clean", "dev_other"):
        for e in d[s]["grid"]:
            g.setdefault((e["w_lm"], e["w_kenlm"]), {})[s] = e["wer"]
    both = {k: v for k, v in g.items() if len(v) == 2}
    k = min(both, key=lambda k: (both[k]["dev_clean"] + both[k]["dev_other"]) / 2)
    v = both[k]
    ck = str(d.get("ckpt", p)).split("/")[-1]
    print("%-22s w_lm=%-4g w_kenlm=%-4g -> dev_clean %.4f dev_other %.4f mean %.4f" % (
        ck, k[0], k[1], v["dev_clean"], v["dev_other"], (v["dev_clean"] + v["dev_other"]) / 2))
