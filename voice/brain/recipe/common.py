"""T8661 lane C shared bits: the student system prompt, the tool list, and the ONLY text generator
(deepseek-ai/DeepSeek-V4-Pro-0813 on Baseten). Every call is logged to gen_log.jsonl / judge_log.jsonl."""
import json, os, re, threading, time, urllib.request, urllib.error
from pathlib import Path

LANE = Path('/data/workstreams/T8661/work/hf-lane-c')
MODEL = 'deepseek-ai/DeepSeek-V4-Pro-0813'
ROUTE = 'Baseten Model APIs https://inference.baseten.co/v1 (OpenAI-compatible)'
PRICE_IN, PRICE_OUT = 1.32e-6, 3.96e-6   # USD/token from Baseten /v1/models pricing for this id (2026-12-04)
KEY_FILE = os.environ.get('BASETEN_KEY_FILE')
_lock = threading.Lock()
SPEND = {'usd': 0.0, 'calls': 0, 'in': 0, 'out': 0, 'errors': 0}

TOOLS = [
    ('get_weather', 'city, day', 'weather forecast for a city on a day'),
    ('get_stock_quote', 'symbol', 'latest price of a stock ticker'),
    ('calendar_next_event', '', "the user's next calendar event"),
    ('send_message', 'to, text', 'send a text message to a contact'),
    ('set_alarm', 'time', 'set an alarm, time as HH:MM 24h'),
    ('flight_status', 'flight', 'status of a flight number'),
    ('account_balance', 'account', "balance of one of the user's bank accounts"),
    ('smart_home_get', 'device', 'state of a smart home device'),
    ('track_package', 'carrier, id', 'where a parcel is'),
    ('book_table', 'restaurant, people, time', 'book a restaurant table'),
]
TOOL_NAMES = [t[0] for t in TOOLS]

SYS = ("You are a voice assistant. The user's words come from speech recognition and may contain errors; your reply "
       "is spoken aloud. Answer in plain conversational sentences with no markdown, lists, emojis or URLs. Keep it "
       "short: lead with the answer, usually one to three sentences, more only when asked. If the user cuts you off, "
       "drop what you were saying and respond to what they just said.\n"
       "To use a tool, reply with only <tool_call>{\"name\": ..., \"arguments\": {...}}</tool_call>. Tools:\n"
       + "\n".join(f"- {n}({a}): {d}" for n, a, d in TOOLS) +
       "\nTool results arrive as <tool_response>. Only state what a tool actually returned. If it failed, timed out, "
       "came back empty or has not returned yet, say so and offer to try again.")


def _key():
    return Path(KEY_FILE).read_text().strip()


def chat(messages, *, max_tokens=400, temperature=0.8, tag='gen', log='gen_log.jsonl', json_mode=False, retries=8):
    body = {'model': MODEL, 'messages': messages, 'max_tokens': max_tokens, 'temperature': temperature,
            'chat_template_kwargs': {'thinking': False}}
    if json_mode:
        body['response_format'] = {'type': 'json_object'}
    data = json.dumps(body).encode()
    for attempt in range(retries):
        req = urllib.request.Request('https://inference.baseten.co/v1/chat/completions', data=data, method='POST',
                                     headers={'Authorization': 'Api-Key ' + _key(), 'Content-Type': 'application/json'})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                out = json.loads(r.read())
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as e:
            with _lock:
                SPEND['errors'] += 1
                k = 'err_' + str(getattr(e, 'code', type(e).__name__))
                SPEND[k] = SPEND.get(k, 0) + 1
            time.sleep(min(60, 3 * 2 ** attempt))
            continue
        u = out.get('usage') or {}
        pin, pout = int(u.get('prompt_tokens', 0)), int(u.get('completion_tokens', 0))
        usd = pin * PRICE_IN + pout * PRICE_OUT
        assert out.get('model', MODEL) == MODEL, out.get('model')
        with _lock:
            SPEND['usd'] += usd; SPEND['calls'] += 1; SPEND['in'] += pin; SPEND['out'] += pout
            with open(LANE / log, 'a') as f:
                f.write(json.dumps({'ts': time.strftime('%FT%TZ', time.gmtime()), 'model': MODEL, 'route': ROUTE,
                                    'tag': tag, 'prompt_tokens': pin, 'completion_tokens': pout,
                                    'usd': round(usd, 6), 'secs': round(time.time() - t0, 2),
                                    'finish': out['choices'][0].get('finish_reason')}) + '\n')
        return out['choices'][0]['message'].get('content') or ''
    return None


def parse_json(text):
    if text is None:
        return None
    m = re.search(r'\{.*\}|\[.*\]', text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def norm(s):
    return re.sub(r'\s+', ' ', re.sub(r"[^a-z0-9' ]", ' ', s.lower())).strip()
