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
OUT = Path(str((Path(__file__).resolve().parents[1] / 'corpus/rl-reasoning-kld.raw')))
META = Path(str((Path(__file__).resolve().parents[1] / 'corpus/rl-reasoning-kld.meta.json')))
HEADER_RE = re.compile(r"(?m)^=== (RL/\w+) #(\d+) ===\n")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def body_digest(text):
    return digest(re.sub(r"\s+", " ", text).strip().lower().encode())


def parse_corpus(text):
    parts = HEADER_RE.split(text)
    rows = []
    for i in range(1, len(parts), 3):
        rows.append({"tag": parts[i], "id": int(parts[i + 1]), "body": parts[i + 2].strip("\n")})
    return rows


def ranked(items, salt, field):
    return sorted(items, key=lambda x: digest(f"{salt}|{x[field]}".encode()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trim-code", type=int, default=24)
    ap.add_argument("--scenes", type=int, default=6)
    ap.add_argument("--min-total", type=int, default=28000)
    ap.add_argument("--max-total", type=int, default=60000)
    args = ap.parse_args()

    data_root = os.environ.get("MERNIK_DATA_ROOT")
    if not data_root:
        ap.error("set MERNIK_DATA_ROOT to the directory containing Downloads/")
    threejs_path = Path(data_root) / "Downloads/train-00000.parquet"
    top_path = Path(data_root) / "rl-reasoning-kld.raw"

    base_bytes = BASE.read_bytes()
    base_text = base_bytes.decode("utf-8")
    rows = parse_corpus(base_text)

    code = [r for r in rows if r["tag"] == "RL/code"]
    removed_code = ranked(code, "trim-code-kld", "id")[: args.trim_code]
    removed_code_keys = {(r["tag"], r["id"]) for r in removed_code}
    kept = [r for r in rows if r["tag"] != "RL/music" and (r["tag"], r["id"]) not in removed_code_keys]

    table = pq.read_table(threejs_path)
    messages = table["messages"].to_pylist()
    ids = table["id"].to_pylist()
    titles = table["title"].to_pylist()
    domains = table["domain"].to_pylist()
    levels = table["level"].to_pylist()
    voxels = table["voxel"].to_pylist()

    candidates = []
    for i, msgs in enumerate(messages):
        assistant = [m for m in msgs if m["role"] == "assistant"]
        if not assistant:
            continue
        reasoning = assistant[0].get("reasoning_content") or ""
        answer = assistant[0].get("content") or ""
        prompt = "\n\n".join(m.get("content") or "" for m in msgs if m["role"] == "user")
        system = "\n\n".join(m.get("content") or "" for m in msgs if m["role"] == "system")
        total = len(system) + len(prompt) + len(reasoning) + len(answer)
        if not (args.min_total <= total <= args.max_total):
            continue
        if len(reasoning) < 10000 or len(answer) < 5000 or not prompt:
            continue
        candidates.append({
            "index": i,
            "id": ids[i],
            "title": titles[i],
            "domain": domains[i],
            "level": levels[i],
            "voxel": voxels[i],
            "system": system,
            "prompt": prompt,
            "reasoning": reasoning,
            "answer": answer,
            "total": total,
        })

    selected = []
    used_domains = set()
    for row in ranked(candidates, "threejs-kld", "index"):
        if row["domain"] in used_domains:
            continue
        selected.append(row)
        used_domains.add(row["domain"])
        if len(selected) >= args.scenes:
            break
    if len(selected) < args.scenes:
        for row in ranked(candidates, "threejs-kld", "index"):
            if row in selected:
                continue
            selected.append(row)
            if len(selected) >= args.scenes:
                break
    selected.sort(key=lambda x: x["index"])

    next_id = 5001
    used_ids = {r["id"] for r in rows}
    added = []
    for row in selected:
        while next_id in used_ids:
            next_id += 1
        body_parts = []
        if row["system"]:
            body_parts.append("[system]\n" + row["system"])
        body_parts.append("[user]\n" + row["prompt"])
        body_parts.append("[assistant thinking]\n" + row["reasoning"])
        body_parts.append("[assistant answer]\n" + row["answer"])
        body = "\n\n".join(body_parts)
        kept.append({"tag": "RL/threejs", "id": next_id, "body": body})
        added.append({
            "id": next_id,
            "scene_id": row["id"],
            "source_index": row["index"],
            "title": row["title"],
            "domain": row["domain"],
            "level": row["level"],
            "voxel": row["voxel"],
            "chars_prompt": len(row["prompt"]),
            "chars_reasoning": len(row["reasoning"]),
            "chars_answer": len(row["answer"]),
            "chars_total": row["total"],
        })
        used_ids.add(next_id)
        next_id += 1

    out_text = "\n\n".join(f"=== {r['tag']} #{r['id']} ===\n{r['body']}" for r in kept).rstrip() + "\n"
    out_bytes = out_text.encode("utf-8")
    OUT.write_bytes(out_bytes)
    top_path.write_bytes(out_bytes)

    counts = Counter(r["tag"] for r in kept)
    meta = {
        "version": "rl-reasoning-kld",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "base": {"path": str(BASE), "sha256": digest(base_bytes), "rows": len(rows)},
        "threejs": {
            "path": str(threejs_path),
            "sha256": digest(threejs_path.read_bytes()),
            "rows": table.num_rows,
        },
        "selection": {
            "removed_tag": "RL/music",
            "trimmed_code": args.trim_code,
            "scenes": args.scenes,
            "scene_min_total": args.min_total,
            "scene_max_total": args.max_total,
            "scene_rule": "deterministic sha256 order, one domain per pick, full reasoning and answer",
            "trimmed_code_ids": [{"id": r["id"], "chars": len(r["body"])} for r in removed_code],
        },
        "counts": dict(sorted(counts.items())),
        "rows": len(kept),
        "chars": len(out_text),
        "estimated_chunks_1024": round(len(out_text) / 4 / 1024, 1),
        "added": added,
        "result": {"path": str(OUT), "sha256": digest(out_bytes)},
    }
    META.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")

    print(json.dumps({k: meta[k] for k in ("version", "counts", "rows", "chars", "estimated_chunks_1024", "result")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
