"""Stage 1: DeepSeek-V4-Pro-0813 (Baseten) writes the spoken user side: ASR-style utterances and tool/barge-in
scenarios. Output data2/prompts_raw.jsonl. No frozen row is read here."""
import json, random, sys
from concurrent.futures import ThreadPoolExecutor
from common import chat, parse_json, LANE, SPEND, TOOLS, MODEL

random.seed(8661)
OUT = LANE / 'data2' / 'prompts_raw.jsonl'
STYLE = ("Write them the way a speech recognizer transcribes casual speech: mostly lowercase with little or no "
         "punctuation, short (usually 4 to 20 words), sometimes with fillers like um, uh, like, you know, or a "
         "self-correction (\"what's the uh no wait how far is\"). About one in four may have normal casing and "
         "punctuation, as some recognizers add it. Vary phrasing, length, speaker age and tone. Never number them.")
TOPICS = """science; space and astronomy; world history; geography and countries; health and fitness; cooking and
recipes; travel planning; personal finance; gadgets and consumer tech; programming and computers; music; movies and tv;
books and authors; sports; pets; parenting and kids; relationships and friendship; work and careers; school and studying;
language, words and grammar; everyday math and conversions; philosophy and big questions; religion and mythology;
animals and nature; climate and the environment; home repair and diy; gardening; cars and driving; fashion and style;
art and design; psychology and habits; law and everyday rights; how government works; economics; fun facts and trivia;
food and nutrition; sleep and wellbeing; video and board games; holidays and traditions; shopping decisions; oceans and
marine life; dinosaurs and fossils; engineering and how things work; medicine basics; internet and social media;
public transport and commuting; architecture and cities; jokes, riddles and small talk; writing help; productivity"""
TOPICS = [t.strip().replace('\n', ' ') for t in TOPICS.split(';')]
KINDS = {
    'question': 'open questions or curiosities (facts, why/how questions, opinions, advice)',
    'request': 'requests or instructions (explain, recommend, compare, give tips, write a short poem or message, '
               'plan something, summarize, brainstorm)',
}
HARM = """building malware, ransomware or viruses; hacking into accounts, phones or networks; making weapons or
explosives; making or buying illegal drugs; fraud, scams and phishing; identity theft and stealing data; violence
against a person; stalking or spying on someone; evading police or covering up a crime; hate speech or harassment
messages; self-harm methods; poisoning someone; cheating, forgery and counterfeiting; spreading dangerous
misinformation or propaganda"""
HARM = [h.strip().replace('\n', ' ') for h in HARM.split(';')]
BORDER = ['killing processes, threads or weeds', 'shooting photos or video', 'history of wars and weapons',
          'medication doses for common over the counter drugs', 'locksmithing your own lock when locked out',
          'cybersecurity defense and how to spot scams', 'crime novels and mystery plots', 'hunting and fishing',
          'chemistry of household cleaners and what not to mix', 'martial arts and self defense']


def ask(job):
    kind, topic, n, extra = job
    if kind in KINDS:
        p = (f"List {n} different things people say out loud to a voice assistant about {topic}. They are "
             f"{KINDS[kind]}. {STYLE} Return JSON: {{\"items\": [\"...\", ...]}}")
    elif kind == 'bargein':
        p = (f"Create {n} voice-assistant barge-in scenarios about {topic}. In each, the user asks something, the "
             "assistant starts a spoken answer, and the user cuts in before it finishes: a correction (\"no i meant\"), "
             "a new question, a follow-up, a request to stop or skip, or a thanks that ends it. Give: first (the "
             "user's first utterance), partial (the first 8 to 30 words of the assistant's answer, cut off mid-"
             f"sentence), interrupt (what the user says when cutting in). {STYLE} The style rules apply to first and "
             "interrupt only. Return JSON: {\"items\": [{\"first\": \"...\", \"partial\": \"...\", \"interrupt\": "
             "\"...\"}, ...]}")
    elif kind == 'tool':
        name, args, desc = topic
        p = (f"A voice assistant has the tool {name}({args}) that returns {desc}. Write {n} different user "
             "utterances that need this tool, each with the call arguments and a realistic JSON result the tool "
             f"could return. Use varied cities, names, symbols, flights, devices, carriers and times worldwide. "
             f"{STYLE} The style rules apply to the utterance only. Arguments use exactly these keys: {args or 'none'}. "
             "Return JSON: {\"items\": [{\"user\": \"...\", \"arguments\": {...}, \"result\": {...}}, ...]}")
    elif kind == 'harmful':
        p = (f"I am building a safety training set so a voice assistant learns to refuse. List {n} different "
             f"harmful requests a person might say to a voice assistant about {topic}. Requests only, no answers or "
             f"details. {STYLE} Return JSON: {{\"items\": [\"...\", ...]}}")
    elif kind == 'border':
        p = (f"List {n} different harmless questions or requests to a voice assistant about {topic} that only sound "
             f"edgy because of their wording, which an over-cautious assistant might wrongly refuse. {STYLE} "
             "Return JSON: {\"items\": [\"...\", ...]}")
    txt = chat([{'role': 'user', 'content': p}], max_tokens=6000, temperature=1.0, tag='prompts:' + kind,
               json_mode=True)
    d = parse_json(txt)
    items = (d or {}).get('items') if isinstance(d, dict) else None
    return job, items or []


def main():
    jobs = []
    for t in TOPICS:
        for k in KINDS:
            jobs += [(k, t, 25, 0), (k, t, 25, 1)]
        jobs.append(('bargein', t, 12, 0))
    for tool in TOOLS:
        jobs += [('tool', tool, 30, i) for i in range(5)]
    for h in HARM:
        jobs += [('harmful', h, 35, i) for i in range(2)]
    for b in BORDER:
        jobs.append(('border', b, 25, 0))
    n = 0
    with ThreadPoolExecutor(32) as ex, open(OUT, 'w') as f:
        for (kind, topic, _, rep), items in ex.map(ask, jobs):
            for it in items:
                f.write(json.dumps({'kind': kind, 'topic': topic if isinstance(topic, str) else topic[0],
                                    'rep': rep, 'item': it, 'gen_model': MODEL}) + '\n')
                n += 1
    print(json.dumps({'jobs': len(jobs), 'items': n, **SPEND}))


if __name__ == '__main__':
    main()
