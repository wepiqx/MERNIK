#!/usr/bin/env python3
import os
import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq

BASE = Path(str((Path(__file__).resolve().parents[1] / 'corpus/rl_reasoning_mini.raw')))
OUT = Path(str((Path(__file__).resolve().parents[1] / 'corpus/rl_reasoning_v0.2.raw')))
META = Path(str((Path(__file__).resolve().parents[1] / 'corpus/rl_reasoning_v0.2.meta.json')))
HEADER_RE = re.compile(r"(?m)^=== (RL/\w+) #(\d+) ===\n")


def sha256_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def norm(text):
    return re.sub(r"\s+", " ", text).strip().lower()


def parse_corpus(text):
    parts = HEADER_RE.split(text)
    rows = []
    for i in range(1, len(parts), 3):
        rows.append({"tag": parts[i], "id": int(parts[i + 1]), "body": parts[i + 2].strip("\n")})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--min-chars", type=int, default=400)
    ap.add_argument("--max-chars", type=int, default=5000)
    args = ap.parse_args()

    data_root = os.environ.get("MERNIK_DATA_ROOT")
    if not data_root:
        ap.error("set MERNIK_DATA_ROOT to the directory containing Downloads/")
    parquet_path = Path(data_root) / "Downloads/code.parquet"
    top_path = Path(data_root) / "rl_reasoning_v0.2.raw"

    base_text = BASE.read_bytes().decode("utf-8")
    rows = parse_corpus(base_text)
    old_code = [r["body"] for r in rows if r["tag"] == "RL/code"]
    old_norm = {sha256_text(norm(x)) for x in old_code}

    table = pq.read_table(parquet_path)
    prompt_lists = table["prompt"].to_pylist()
    instance_ids = table["extra_info"].to_pylist()
    texts = ["\n\n".join(m["content"] for m in p).strip() for p in prompt_lists]

    candidates = []
    seen = set()
    for i, text in enumerate(texts):
        if not (args.min_chars <= len(text) <= args.max_chars):
            continue
        if "\x00" in text:
            continue
        h = sha256_text(norm(text))
        if h in old_norm or h in seen:
            continue
        seen.add(h)
        candidates.append((i, text, h))

    selected = sorted(
        candidates,
        key=lambda x: hashlib.sha256(f"rl-reasoning-v0.2|{x[0]}".encode()).hexdigest(),
    )[: args.n]
    selected.sort(key=lambda x: x[0])

    kept = [r for r in rows if r["tag"] != "RL/music"]
    used_ids = {r["id"] for r in rows}
    next_id = 3001
    added = []
    for i, text, h in selected:
        while next_id in used_ids:
            next_id += 1
        row = {"tag": "RL/code", "id": next_id, "body": text}
        used_ids.add(next_id)
        kept.append(row)
        instance = instance_ids[i] or {}
        added.append({
            "id": next_id,
            "source_index": i,
            "instance_id": instance.get("instance_id"),
            "sha256": h,
            "chars": len(text),
        })
        next_id += 1

    out_text = "\n\n".join(f"=== {r['tag']} #{r['id']} ===\n{r['body']}" for r in kept).rstrip() + "\n"
    OUT.write_bytes(out_text.encode("utf-8"))
    top_path.write_bytes(out_text.encode("utf-8"))

    counts = Counter(r["tag"] for r in kept)
    meta = {
        "version": "rl-reasoning-v0.2",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "base": {"path": str(BASE), "sha256": sha256_text(base_text), "rows": len(rows)},
        "source": {
            "path": str(parquet_path),
            "sha256": hashlib.sha256(parquet_path.read_bytes()).hexdigest(),
            "rows": table.num_rows,
        },
        "selection": {
            "rule": "deterministic sha256 order over source index; dedupe normalized text against base RL/code",
            "min_chars": args.min_chars,
            "max_chars": args.max_chars,
            "requested": args.n,
            "added": len(added),
            "removed_tag": "RL/music",
        },
        "counts": dict(sorted(counts.items())),
        "rows": len(kept),
        "result": {"path": str(OUT), "sha256": sha256_text(out_text), "chars": len(out_text)},
        "added": added,
    }
    META.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")

    print(json.dumps({k: meta[k] for k in ("version", "counts", "rows", "result")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
