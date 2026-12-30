#!/usr/bin/env python3
"""HumanEval runner using /v1/chat/completions with template.

Server lifecycle: point at a running server via HUMANEVAL_SERVER (manual
chain), or set HUMANEVAL_SERVE_MODEL=/path/to/model.gguf and the runner
serves it itself on HUMANEVAL_SERVER's port — and ALWAYS kills it at the
end (pass, fail or crash), so no ghost server eats VRAM overnight. A busy
port aborts LOUDLY instead of stealing the GPU (strict queue).
"""
import json
import os
import signal
import socket
import subprocess
import sys
import time
from urllib.parse import urlparse
import requests
from human_eval.data import read_problems, write_jsonl
from human_eval.evaluation import evaluate_functional_correctness

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import protocol

SERVER_URL = os.environ.get("HUMANEVAL_SERVER", "http://127.0.0.1:28082")
SERVE_MODEL = os.environ.get("HUMANEVAL_SERVE_MODEL")
SERVER_BIN = protocol.SERVER_BIN
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_FILE = os.environ.get(
    "HUMANEVAL_OUT",
    os.path.join(REPO_ROOT, "eval_results", "humaneval_opts.jsonl"),
)


def _f(name, default):
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return float(default)


# Protocol lives in protocol.py — one source of truth, drift-proof.
# (This runner used to default presence_penalty to 1.5 and max_tokens to
# 1024 while the documented protocol says 0.0 / 2048.)
SAMPLE = {k: v for k, v in protocol.sample_params().items() if k != "max_tokens"}


def generate_message(problem, max_tokens=None):
    """Full chat message dict (content + reasoning_content) and usage."""
    if max_tokens is None:
        max_tokens = protocol.sample_params()["max_tokens"]
    resp = requests.post(
        f"{SERVER_URL}/v1/chat/completions",
        json={
            "messages": [
                {
                    "role": "system",
                    "content": "You are an expert Python programmer. Complete the following function. Return ONLY Python code inside a fenced block ```python...```",
                },
                {"role": "user", "content": problem["prompt"]},
            ],
            "max_tokens": max_tokens,
            **SAMPLE,
        },
        timeout=300,
    )
    resp.raise_for_status()
    d = resp.json()["choices"][0]
    return d["message"], resp.json().get("usage") or {}


def generate(problem, max_tokens=None):
    msg, _usage = generate_message(problem, max_tokens)
    return msg.get("content") or ""


def extract_code(text):
    text = text.strip()
    if "```python" in text:
        text = text.split("```python")[1]
        if "```" in text:
            text = text.split("```")[0]
    return text.strip()


def _port_busy(port):
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _serve_own_model():
    """Serve HUMANEVAL_SERVE_MODEL on SERVER_URL's port. Returns Popen."""
    port = urlparse(SERVER_URL).port or 28082
    if _port_busy(port):
        raise SystemExit(
            f"refusing to serve: port {port} busy (strict queue) — "
            f"other battery running, retry when free.")
    log = open("/tmp/he_serve_%d.log" % port, "w")
    extra = os.environ.get("HUMANEVAL_SERVER_ARGS", "").split()
    base = list(protocol.SERVER_ARGS)
    # HE_CTX replaces the protocol default -c (avoids duplicate -c flags,
    # whose winner is parser-dependent). Unset = protocol default 8192.
    if os.environ.get("HE_CTX"):
        drop = base.index("-c") if "-c" in base else -1
        if drop >= 0:
            del base[drop:drop + 2]
        extra = ["-c", os.environ["HE_CTX"]] + extra
    p = subprocess.Popen(
        [SERVER_BIN, "-m", SERVE_MODEL, "--port", str(port)]
        + base + extra,
        stdout=log, stderr=subprocess.STDOUT)
    for _ in range(120):
        try:
            r = requests.get(f"{SERVER_URL}/health", timeout=5)
            if r.status_code == 200:
                print(f"serving {SERVE_MODEL} on {port}", flush=True)
                return p
        except Exception:
            pass
        if p.poll() is not None:
            raise SystemExit("own server died during load, see "
                             f"/tmp/he_serve_{port}.log")
        time.sleep(5)
    p.send_signal(signal.SIGTERM)
    raise SystemExit(f"own server on {port} never healthy — killed")


def main():
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    srv = _serve_own_model() if SERVE_MODEL else None
    try:
        _battery()
    finally:
        if srv is not None:
            srv.send_signal(signal.SIGTERM)
            print("own server killed — GPU free", flush=True)


def _battery():
    # preflight: never silently score 164 empty completions against a dead
    # server (that failure mode already cost us one battery).
    t0 = time.time()
    print(f"battery start: {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    # Protocol stamp: results used to carry no provenance, so a battery run
    # off-protocol was indistinguishable from a clean one. Sidecar file.
    meta = protocol.battery_meta(
        SERVER_URL, SERVE_MODEL,
        extra=os.environ.get("HUMANEVAL_SERVER_ARGS", "").split())
    meta["out"] = os.path.basename(OUTPUT_FILE)
    print(protocol.banner(meta), flush=True)
    try:
        r = requests.get(f"{SERVER_URL}/health", timeout=10)
        r.raise_for_status()
    except Exception as e:
        raise SystemExit(f"server not healthy at {SERVER_URL}: {e}")
    problems = read_problems()
    results = []
    items = sorted(problems.items())
    # chunked batteries (long-ctx servers accumulate commit; restart between
    # chunks): HE_CHUNK="start,count" slices the sorted task list. Order of
    # the output file is preserved, so chunk files concatenate cleanly.
    chunk = os.environ.get("HE_CHUNK", "")
    if chunk:
        s, n = (int(x) for x in chunk.split(","))
        items = items[s:s + n]
    total = len(items)

    # Streaming outputs: results are appended to OUTPUT_FILE line-by-line
    # (flushed per task) and every generation (reasoning + content) goes
    # to a sidecar log, so a battery killed mid-run still leaves usable,
    # inspectable output instead of nothing. (Found missing the hard way
    # on the Zaya @3200 battery: ~2.6 min/task of thinking-token bloat
    # with no partial file to inspect.)
    gen_log_path = OUTPUT_FILE + ".generations.log"
    out_f = open(OUTPUT_FILE, "w")
    gen_f = open(gen_log_path, "w")
    print(f"streaming results -> {OUTPUT_FILE}\n"
          f"streaming generations -> {gen_log_path}", flush=True)

    for i, (task_id, problem) in enumerate(items):
        # mid-run watchdog: a dead server must abort LOUDLY, never silently
        # score 100+ empties (that failure mode already cost us two batteries:
        # TD-SMAPE-1st and MSE-5100 were scored dead and had to be rerun).
        if i % 10 == 0:
            try:
                r = requests.get(f"{SERVER_URL}/health", timeout=10)
                r.raise_for_status()
            except Exception as e:
                raise SystemExit(
                    f"server died mid-run at task {i}/{total}: {e}. "
                    f"Results so far DISCARDED (not scored).")
        print(f"[{i+1}/{total}] {task_id} ... ", end="", flush=True)
        t_task = time.time()
        try:
            msg, usage = generate_message(problem)
            raw = msg.get("content") or ""
            code = extract_code(raw) or raw
            rec = {"task_id": task_id, "completion": code}
            results.append(rec)
            out_f.write(json.dumps(rec) + "\n")
            out_f.flush()
            os.fsync(out_f.fileno())
            ntok = usage.get("completion_tokens", "?")
            gen_f.write(f"\n===== {task_id} ({time.time() - t_task:.1f}s, "
                        f"completion_tokens={ntok}) =====\n"
                        f"[reasoning]\n{msg.get('reasoning_content') or ''}\n"
                        f"[content]\n{raw}\n")
            gen_f.flush()
            print(f"OK ({time.time() - t_task:.0f}s, {ntok} tok)", flush=True)
        except Exception as e:
            print(f"ERROR: {e}", flush=True)
            rec = {"task_id": task_id, "completion": ""}
            results.append(rec)
            out_f.write(json.dumps(rec) + "\n")
            out_f.flush()
            gen_f.write(f"\n===== {task_id} =====\n[error] {e}\n")
            gen_f.flush()
        time.sleep(0.1)

    out_f.close()
    gen_f.close()

    write_jsonl(OUTPUT_FILE, results)
    dt = time.time() - t0
    meta["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    meta["battery_min"] = round(dt / 60, 1)
    meta["s_per_task"] = round(dt / len(results), 1)
    meta["n_tasks"] = len(results)
    meta["empties"] = sum(1 for r in results if not r["completion"].strip())
    side = protocol.write_meta(OUTPUT_FILE, meta)
    print(f"\nSaved {len(results)} to {OUTPUT_FILE}")
    print(f"battery time: {dt/60:.1f} min ({dt/len(results):.1f} s/task over {len(results)} tasks)")
    print(f"empties: {meta['empties']}/{len(results)}   protocol sidecar: {side}")

    print("\n--- Evaluating pass@1 ---")
    r = evaluate_functional_correctness(sample_file=OUTPUT_FILE, k=[1], n_workers=4)
    print(f"pass@1: {r}")


if __name__ == "__main__":
    main()
