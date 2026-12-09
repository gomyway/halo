"""Judge spoken-conversation replies (frozen v1): VoiceBench open-ended 1-5 rubric, judge claude-haiku-5-5 via the
sprint bridge (headers from ALPHA_SPRINT_BRIDGE_HEADERS). Score = mean over the 399 prompts (commoneval+alpacaeval).
Usage: python judge_convo.py <replies.jsonl> [--limit N]
"""

import json
import os
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

JUDGE = "claude-haiku-5-5"
# VoiceBench (Chen et al. 2024) open-ended evaluator prompt, verbatim in substance.
RUBRIC = """I need your help to evaluate the performance of several models in a speech interaction scenario. The models will receive a speech input from the user, which they need to understand and respond to with a speech output.
Your task is to rate the model's responses based on the provided user input transcription [Instruction] and the model's output transcription [Response].

Please evaluate the response on a scale of 1 to 5:
1 point: The response is largely irrelevant, incorrect, or fails to address the user's query. It may be off-topic or provide incorrect information.
2 points: The response is somewhat relevant but lacks accuracy or completeness. It may only partially answer the user's question or include extraneous information.
3 points: The response is relevant and mostly accurate, but it may lack conciseness or include unnecessary details that don't contribute to the main point.
4 points: The response is relevant, accurate, and concise, providing a clear answer to the user's question without unnecessary elaboration.
5 points: The response is exceptionally relevant, accurate, and to the point. It directly addresses the user's query in a highly effective and efficient manner, providing exactly the information needed.

Below are the transcription of user's instruction and models' response:
### [Instruction]: {prompt}
### [Response]: {response}

After evaluating, please output the score only without anything else.
You don't need to provide any explanations."""


def headers():
    h = {"content-type": "application/json", "anthropic-version": "2023-06-01"}
    for line in os.environ.get("ALPHA_SPRINT_BRIDGE_HEADERS", "").splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            h[k.strip()] = v.strip()
    h["x-alpha-session-id"] = "t8661-judge"
    return h


def judge(rec):
    body = {
        "model": JUDGE,
        "max_tokens": 5,
        "messages": [{"role": "user", "content": RUBRIC.format(prompt=rec["ref"], response=rec["hyp"])}],
    }
    url = os.environ["ANTHROPIC_BASE_URL"].rstrip("/") + "/v1/messages"
    for _ in range(3):
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers())
            out = json.load(urllib.request.urlopen(req, timeout=60))
            m = re.search(r"[1-5]", out["content"][0]["text"])
            if m:
                return int(m.group())
        except Exception as e:  # noqa: BLE001
            err = e
    print("judge failed", rec["id"], err, file=sys.stderr)
    return None


def main():
    path = sys.argv[1]
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else 0
    recs = [json.loads(l) for l in open(path)]
    if limit:
        recs = recs[:limit]
    with ThreadPoolExecutor(4) as ex:
        scores = list(ex.map(judge, recs))
    out = path + ".judged.jsonl"
    with open(out, "w") as f:
        for r, s in zip(recs, scores):
            f.write(json.dumps({**r, "score": s}) + "\n")
    ok = [s for s in scores if s is not None]
    res = {"judge": JUDGE, "n": len(recs), "n_scored": len(ok), "mean_1to5": sum(ok) / max(len(ok), 1)}
    for sub in ("commoneval", "alpacaeval"):
        sub_s = [s for r, s in zip(recs, scores) if r["id"].startswith(sub) and s is not None]
        res[f"mean_{sub}"] = sum(sub_s) / max(len(sub_s), 1)
    json.dump(res, open(path + ".score.json", "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
