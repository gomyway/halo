"""T8661 CUDA voice stack (turn time): VoiceEdge ears -> LM8 v2 rescorer -> Halo brain (streamed, first clause) ->
a PRIVATE Kokoro-82M worker (this process's child, stdin/stdout pipes, offline, local files). Local only.

One global lock is held for the whole turn, tail included: no two turns share the base or race set_adapter. The HTTP
response ends as soon as the first TTS audio exists; the rest of the reply, its full synthesis, DNSMOS and the
compute-apps reading run after it under the same lock and are appended to tails.jsonl."""
import faulthandler, io, json, os, queue, re, socket, subprocess, sys, threading, time, traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
CFG = json.load(open(sys.argv[1]))
sys.path.insert(0, CFG["pylib"])
sys.path.insert(0, os.path.dirname(CFG["ears_script"]))
import numpy as np, soundfile as sf, torch
from scipy.signal import resample_poly
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, StoppingCriteria,
                          StoppingCriteriaList, TextIteratorStreamer)
from peft import PeftModel
import ears_nbest as E

faulthandler.enable()
T0 = time.perf_counter()
dev = "cuda"
TO = CFG["timeouts"]
LOG = open(CFG["folder"] + "/server_events.log", "a", buffering=1)


def log(**kw):
    LOG.write(json.dumps({"at": time.time(), **kw}) + "\n")


def gib(x):
    return round(x / 2 ** 30, 3)


class TTS:
    """The private Kokoro worker: a child process on pipes (no socket); restarted after a timeout."""
    def __init__(self):
        self.p, self.q = None, None
        self.start()

    def start(self):
        if self.p and self.p.poll() is None:
            self.p.kill(); self.p.wait(10)
        self.p = subprocess.Popen([CFG["tts_python"], CFG["tts_worker"], CFG["tts_files"]], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=open(CFG["folder"] + "/tts_worker.log", "ab"),
                                  env=CFG["tts_env"], cwd=CFG["folder"], text=True, bufsize=1)
        self.q = queue.Queue()
        threading.Thread(target=self._read, args=(self.p, self.q), daemon=True).start()
        ready = self.q.get(timeout=TO["tts_start"])
        if not ready.get("ready"):
            raise RuntimeError(f"tts worker not ready: {ready}")
        self.ready = ready

    @staticmethod
    def _read(p, q):
        for line in p.stdout:
            try:
                q.put(json.loads(line))
            except ValueError:
                pass
        q.put({"eof": True})

    def speak(self, text, path, on_first=None, timeout=None):
        """Returns (first_audio_s, samples, total_s); on_first() fires the moment the first chunk exists."""
        t = time.perf_counter()
        self.p.stdin.write(json.dumps({"text": text, "path": path}) + "\n"); self.p.stdin.flush()
        first = None
        while True:
            try:
                ev = self.q.get(timeout=timeout or TO["tts_first"])
            except queue.Empty:
                self.start()
                raise TimeoutError(f"tts worker gave no audio within {timeout or TO['tts_first']} s (restarted)")
            if ev.get("eof") or ev.get("error"):
                err = ev.get("error") or "tts worker exited"
                self.start()
                raise RuntimeError(err)
            if "chunk" in ev and first is None:
                first = time.perf_counter() - t
                if on_first:
                    on_first(first)
            if ev.get("done"):
                return first, ev.get("samples"), time.perf_counter() - t


def quant():
    if CFG["base_dtype"] == "bf16":
        return {}
    return {"quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                      bnb_4bit_compute_dtype=torch.bfloat16)}


tts = TTS()
MEM = {"after_tts_worker_gib": gib(torch.cuda.memory_reserved())}
ears = E.Ears(dev)
torch.cuda.synchronize()
MEM["after_ears_gib"] = gib(torch.cuda.memory_reserved())
tok = AutoTokenizer.from_pretrained(CFG["brain_tokenizer"])
tok.pad_token = tok.pad_token or tok.eos_token
base = AutoModelForCausalLM.from_pretrained(CFG["base"], dtype=torch.bfloat16, device_map={"": 0},
                                            attn_implementation="sdpa", **quant()).eval()
lm = PeftModel.from_pretrained(base, CFG["brain_adapter"], adapter_name="brain")
lm.load_adapter(CFG["lm8_adapter"], adapter_name="lm8")
lm.eval()
torch.cuda.synchronize()
MEM["after_8b_base_plus_adapters_gib"] = gib(torch.cuda.memory_reserved())
SYS = open(CFG["sys_prompt"]).read().strip()
WTS = CFG["weights"]
NB = dict(CFG["nbest_cfg"])
LOAD_S = round(time.perf_counter() - T0, 1)
LOCK = threading.Lock()
STATE = {"n": 0, "ok": 0, "failed": 0, "stuck": []}
CLAUSE = re.compile(r"[,;:.!?](\s|$)")


class StageTimeout(Exception):
    pass


def stage(name, fn, timeout):
    """Run fn in a thread; past timeout log its traceback server-side and fail only this turn. The thread is kept
    in STATE['stuck'] and the lock is held until it drains (bounded), so no next turn races it."""
    box = {}

    def body():
        try:
            box["v"] = fn()
        except BaseException as e:  # noqa: BLE001 - carried to the caller
            box["e"] = e
            box["tb"] = traceback.format_exc()
    th = threading.Thread(target=body, name=f"stage-{name}", daemon=True)
    th.start(); th.join(timeout)
    if th.is_alive():
        frame = sys._current_frames().get(th.ident)
        tb = "".join(traceback.format_stack(frame)) if frame else "?"
        log(event="stage_timeout", stage=name, timeout_s=timeout, traceback=tb[-4000:])
        STATE["stuck"].append(th)
        raise StageTimeout(f"{name} exceeded {timeout} s")
    if "e" in box:
        log(event="stage_error", stage=name, traceback=box["tb"][-4000:])
        raise box["e"]
    return box.get("v")


def drain_stuck():
    end = time.time() + TO["drain"]
    for th in list(STATE["stuck"]):
        th.join(max(0.0, end - time.time()))
        if not th.is_alive():
            STATE["stuck"].remove(th)
    return not STATE["stuck"]


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def rss_gib():
    with open("/proc/self/status") as f:
        return round(int(next(l for l in f if l.startswith("VmRSS:")).split()[1]) / 2 ** 20, 3)


def compute_apps():
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
        return [dict(zip(("pid", "process", "mib"), [x.strip() for x in l.split(",")])) for l in out.splitlines()
                if l.strip()]
    except Exception as e:  # noqa: BLE001 - a reading, not a stage
        return [{"error": str(e)[:200]}]


@torch.inference_mode()
def lm_sums(model, tk, texts, batch):
    """SUM of token log-probs of each text on its own (BOS + text), right-padded: the lm_rescore form."""
    out = []
    tk.padding_side = "right"
    for k in range(0, len(texts), batch):
        t = [x if x.strip() else " " for x in texts[k:k + batch]]
        et = tk(t, return_tensors="pt", padding=True).to(dev)
        logits = model(input_ids=et["input_ids"], attention_mask=et["attention_mask"]).logits[:, :-1].float()
        lp = logits.gather(-1, et["input_ids"][:, 1:].unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, -1)
        out += (lp * et["attention_mask"][:, 1:].float()).sum(-1).tolist()
    return out


def decode(x):
    fr = ears.frames(x)
    hyps, n_beams = ears.nbest(fr, NB["nbest"], NB["beam_width"], NB["distinct"])
    return fr, hyps, n_beams


class Stop(StoppingCriteria):
    def __init__(self):
        self.ev = threading.Event()

    def __call__(self, input_ids, scores, **kw):
        return self.ev.is_set()


def first_clause(text):
    """(clause, rest) once text holds a clause: up to , ; : . ! ? (then space) or the first 6 words; else None."""
    m = CLAUSE.search(text)
    if m and len(text[:m.start() + 1].split()) <= 6:
        return text[:m.start() + 1], text[m.start() + 1:]
    words = text.split()
    if len(words) > 6:
        cut = 0
        for w in words[:6]:
            cut = text.index(w, cut) + len(w)
        return text[:cut], text[cut:]
    return None, None


def turn(wav_bytes, emit, n):
    """Measured path up to the first TTS audio; returns tail(), run by the caller under the same lock."""
    torch.cuda.reset_peak_memory_stats()
    x, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != 16000:
        g = np.gcd(sr, 16000); x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
    x = np.ascontiguousarray(x, dtype=np.float32)
    dur = len(x) / 16000
    t0 = sync()  # end of user audio: the whole utterance is in hand

    def ears_stage():
        fr, hyps, n_beams = decode(x)
        emo = ears.emotion(fr)["emotion"]
        torch.cuda.synchronize()
        return hyps, n_beams, emo
    hyps, n_beams, emo = stage("ears", ears_stage, TO["ears"])
    t_ears = time.perf_counter() - t0
    emit({"event": "ears", "ears_1best": hyps[0]["text"] if hyps else "", "emotion": emo, "n_hyps": len(hyps),
          "n_beams_total": n_beams, "ears_s": round(t_ears, 4), "ears_rtf": round(t_ears / max(dur, 1e-9), 5),
          "audio_s": round(dur, 3)})

    def rescore_stage():
        if not hyps:
            return ""
        texts = [h["text"] for h in hyps]
        lm.set_adapter("lm8")
        s8 = lm_sums(lm, tok, texts, CFG["batch8"])
        j = max(range(len(hyps)), key=lambda i: hyps[i]["ctc"] + WTS["LM8"] * s8[i] + WTS["kenlm"] * hyps[i]["lm"]
                + WTS["word_count"] * len(hyps[i]["text"].split()))
        torch.cuda.synchronize()
        return hyps[j]["text"]
    heard = stage("rescore", rescore_stage, TO["rescore"])
    t_resc = time.perf_counter() - t0 - t_ears
    emit({"event": "rescored", "transcript": heard, "rescore_s": round(t_resc, 4)})
    lm.set_adapter("brain")
    msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": f"[emotion={emo}] {heard}"}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=CFG["enable_thinking"],
                                  return_tensors="pt", return_dict=True)["input_ids"].to(dev)
    st = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True, timeout=TO["first_token"])
    stop = Stop()
    gen_err = {}

    def gen():
        try:
            lm.generate(input_ids=ids, max_new_tokens=CFG["max_new"], do_sample=False, streamer=st,
                        stopping_criteria=StoppingCriteriaList([stop]))
        except BaseException:  # noqa: BLE001 - logged, the turn fails on the streamer
            gen_err["tb"] = traceback.format_exc()
            log(event="stage_error", stage="generate", traceback=gen_err["tb"][-4000:])
            st.end()
    th = threading.Thread(target=gen, name="generate", daemon=True)
    tb_ = sync(); th.start()
    text, ttft, clause, rest0 = "", None, None, ""

    def abort(name, why):
        stop.ev.set()
        frame = sys._current_frames().get(th.ident)
        log(event="stage_timeout", stage=name, why=why,
            traceback="".join(traceback.format_stack(frame))[-4000:] if frame else gen_err.get("tb", "?"))
        th.join(TO["drain"])
        if th.is_alive():
            STATE["stuck"].append(th)
        raise StageTimeout(f"{name}: {why}")
    try:
        for piece in st:
            if ttft is None and piece:
                ttft = time.perf_counter() - tb_
                emit({"event": "brain_first_token", "brain_ttft_s": round(ttft, 4)})
            text += piece
            c, _ = first_clause(text)
            if c is not None:
                clause = c
                break
            if time.perf_counter() - tb_ > TO["first_clause"]:
                abort("first_clause", f"no clause within {TO['first_clause']} s ({len(text)} chars)")
    except queue.Empty:
        abort("first_token" if ttft is None else "first_clause", f"no token within {TO['first_token']} s")
    if not text.strip():
        abort("first_token", f"generation ended with no text ({gen_err.get('tb', '')[-300:]})")
    t_clause = time.perf_counter()
    clause = (clause or text).strip()
    emit({"event": "first_clause", "first_clause": clause, "first_clause_s": round(t_clause - tb_, 4),
          "first_clause_from_audio_end_s": round(t_clause - t0, 4)})
    os.makedirs(CFG["audio_dir"], exist_ok=True)
    marks = {}

    def first_audio(s):
        marks["at"] = time.perf_counter()
    try:
        t_tts, _, _ = tts.speak(clause, f"{CFG['audio_dir']}/turn_{n:03d}_first.wav", first_audio, TO["tts_first"])
    except (TimeoutError, RuntimeError):
        stop.ev.set(); th.join(TO["drain"])
        raise
    e2e = marks["at"] - t0  # end of user audio -> first audio from the TTS worker
    emit({"event": "tts_first_audio", "tts_first_audio_s": round(t_tts, 4), "e2e_s": round(e2e, 4)})

    def tail():
        rest, err = "", None
        try:
            for piece in st:
                rest += piece
        except queue.Empty:
            err = "brain rest timed out"
            stop.ev.set()
        th.join(TO["rest"])
        reply = (text + rest).strip()
        rec = {"turn": n, "reply": reply[:600], "reply_tokens": len(tok(reply, add_special_tokens=False)["input_ids"]),
               "peak_alloc_gib": gib(torch.cuda.max_memory_allocated()),
               "peak_reserved_gib": gib(torch.cuda.max_memory_reserved()), "e2e_s": round(e2e, 4),
               "compute_apps": compute_apps(), "rss_gib": rss_gib(), "tail_error": err}
        path = f"{CFG['audio_dir']}/turn_{n:03d}_reply.wav"
        try:
            tts.speak(re.sub(r"[*#`>_]", "", reply) or clause, path, None, TO["tts_full"])
            rec["audio_reply"] = path
            mos = subprocess.run([CFG["mos_python"], CFG["mos_script"], CFG["mos_model"], path], capture_output=True,
                                 text=True, timeout=TO["mos"], env=CFG["tts_env"])
            rec["mos"] = next((json.loads(l) for l in mos.stdout.splitlines() if l.startswith("{")), None)
        except Exception as e:  # noqa: BLE001 - the tail never fails the measured turn
            rec["tail_error"] = f"{type(e).__name__}: {e}"[:300]
            log(event="tail_error", turn=n, traceback=traceback.format_exc()[-3000:])
        with open(CFG["folder"] + "/tails.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
    return tail


def nbest_check(items):
    out, cache = [], {}
    for it in items:
        _, hyps, n_beams = decode(E.load_audio(it, cache))
        out.append({"id": it["id"], "n_hyps": len(hyps), "n_beams_total": n_beams,
                    "top1": hyps[0]["text"] if hyps else ""})
    return out


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, code, body):
        b = json.dumps(body).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if self.path != "/healthz":
            return self._json(404, {"error": "not found"})
        free, total = torch.cuda.mem_get_info()
        alive = tts.p.poll() is None
        self._json(200 if alive else 503, {
            "ok": alive, "tts": {"pid": tts.p.pid, "alive": alive, **tts.ready}, "load_s": LOAD_S,
            "turns": STATE["n"], "ok_turns": STATE["ok"], "failed_turns": STATE["failed"],
            "stuck_threads": len(STATE["stuck"]), "gpu": torch.cuda.get_device_name(),
            "base_dtype": CFG["base_dtype"], "nbest_cfg": NB,
            "allocated_gib": gib(torch.cuda.memory_allocated()), "reserved_gib": gib(torch.cuda.memory_reserved()),
            "peak_reserved_gib": gib(torch.cuda.max_memory_reserved()), "load_steps_reserved_gib": MEM,
            "card_free_gib": gib(free), "card_total_gib": gib(total), "rss_gib": rss_gib(), "pid": os.getpid(),
            "adapters8": list(lm.peft_config), "weights": WTS})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        if not 0 < n <= 32 << 20:
            return self._json(400, {"error": "send 1 byte to 32 MiB"})
        body = self.rfile.read(n)
        if self.path == "/v1/nbest_check":
            req = json.loads(body)
            if not LOCK.acquire(timeout=TO["lock"]):
                return self._json(503, {"error": "busy"})
            try:
                NB.update(req.get("nbest_cfg") or {})
                return self._json(200, {"nbest_cfg": NB, "items": nbest_check(req["items"])})
            except Exception as e:  # noqa: BLE001
                log(event="nbest_check_error", traceback=traceback.format_exc()[-3000:])
                return self._json(500, {"error": f"{type(e).__name__}: {e}"[:400]})
            finally:
                LOCK.release()
        if self.path != "/v1/turn":
            return self._json(404, {"error": "not found"})
        if not LOCK.acquire(timeout=TO["lock"]):
            return self._json(503, {"error": f"lock not free within {TO['lock']} s"})
        try:
            if not drain_stuck():
                return self._json(503, {"error": f"{len(STATE['stuck'])} stage thread(s) still running"})
            self.send_response(200); self.send_header("Content-Type", "application/x-ndjson"); self.end_headers()
            n_ = STATE["n"]; STATE["n"] += 1

            def emit(ev):
                self.wfile.write((json.dumps({**ev, "turn": n_}) + "\n").encode()); self.wfile.flush()
            tail = None
            try:
                tail = turn(body, emit, n_)
                STATE["ok"] += 1
            except Exception as e:  # noqa: BLE001 - only this turn fails
                STATE["failed"] += 1
                log(event="turn_error", turn=n_, traceback=traceback.format_exc()[-4000:])
                try:
                    emit({"event": "error", "error": f"{type(e).__name__}: {e}"[:400]})
                except OSError:
                    pass
            try:  # the response ends here: the client has its first audio
                self.wfile.flush(); self.connection.shutdown(socket.SHUT_WR)
            except OSError:
                pass
            if tail:
                try:
                    tail()
                except Exception:  # noqa: BLE001
                    log(event="tail_error", turn=n_, traceback=traceback.format_exc()[-3000:])
            drain_stuck()
        finally:
            LOCK.release()


print(json.dumps({"ready": True, "load_s": LOAD_S, "port": CFG["port"], "mem": MEM, "base_dtype": CFG["base_dtype"]}),
      flush=True)
ThreadingHTTPServer(("127.0.0.1", CFG["port"]), H).serve_forever()
