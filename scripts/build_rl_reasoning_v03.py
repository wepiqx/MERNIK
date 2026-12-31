#!/usr/bin/env python3
"""Build the MERNIK RL reasoning calibration corpus v0.3 from scratch.

Outputs (relative to the repository root):
  corpus/rl_reasoning_v0.3.raw            PRIMARY: markerless imatrix/KLD text
  corpus/rl_reasoning_v0.3.readable.raw   annotated variant with [section] tags
  corpus/rl_reasoning_v0.3.jsonl          full structured records
  corpus/rl_reasoning_v0.3.meta.json      selection, stats, hashes, provenance

Primary .raw record format (the === headers are kept because the A/B split
tooling keys off them and they are stripped before llama-imatrix capture):

  === RL/<tag> #<id> ===
  <user prompt>

  <assistant thinking>

  <assistant final answer>

The repeated synthetic [system] boilerplate is intentionally NOT written into
the primary .raw (it is ~80 KB of identical text and no parser consumes the
bracket markers).  The unique ccore system constraints are merged into that
record's user text.  The readable variant keeps the explicit
[system]/[user]/[assistant thinking]/[assistant answer] sections, and the
JSONL keeps every field separately.

Tags are limited to RL/code, RL/science, RL/general.  Language, domain and
provenance are stored per record in the meta JSON / JSONL.  Source-specific
wrapper tags (<Thought>/<output>, <think>) are parsed and removed; no output
artifact may contain them.

The selection lists below are explicit and were manually/heuristically vetted
(see corpus/rl_reasoning_v0.3.notes.md).  The script is deterministic and
idempotent: re-running it reproduces the same bytes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "corpus"
OUT_RAW = CORPUS_DIR / "rl_reasoning_v0.3.raw"
OUT_READABLE = CORPUS_DIR / "rl_reasoning_v0.3.readable.raw"
OUT_JSONL = CORPUS_DIR / "rl_reasoning_v0.3.jsonl"
OUT_META = CORPUS_DIR / "rl_reasoning_v0.3.meta.json"

# Dataset location is intentionally NOT hardcoded to any machine-specific
# path.  Resolution order: --downloads CLI, MERNIK_DOWNLOADS,
# $MERNIK_DATA_ROOT/Downloads, then <repo>/Downloads.  The expected layout is:
#   <downloads>/train-00000-of-00001.parquet
#   <downloads>/rl_reasoning_v0.3_src/<dataset>/data/*.parquet
def resolve_downloads(cli_value: str | None = None) -> Path:
    if cli_value:
        return Path(cli_value).expanduser().resolve()
    env_direct = os.environ.get("MERNIK_DOWNLOADS")
    if env_direct:
        return Path(env_direct).expanduser().resolve()
    data_root = os.environ.get("MERNIK_DATA_ROOT")
    if data_root:
        return (Path(data_root).expanduser() / "Downloads").resolve()
    return (ROOT / "Downloads").resolve()


DOWNLOADS = resolve_downloads()
SRC_ROOT = DOWNLOADS / "rl_reasoning_v0.3_src"
MAIN_PARQUET = DOWNLOADS / "train-00000-of-00001.parquet"
LIGHTBLUE_PARQUET = (
    SRC_ROOT
    / "lightblue_r1_multilingual"
    / "data"
    / "train-00000-of-00001.parquet"
)
RU_PARQUET = (
    SRC_ROOT
    / "russian_reasoning"
    / "data"
    / "train-00000-of-00002.parquet"
)
CCORE_SCENES_VAL = (
    SRC_ROOT / "ccore_threejs_scenes" / "data" / "validation-00000.parquet"
)
CCORE_SCENES_T1 = (
    SRC_ROOT / "ccore_threejs_scenes" / "data" / "train-00001.parquet"
)
CCORE_GLB_T0 = (
    SRC_ROOT / "ccore_threejs_glb_assets" / "data" / "train-00000.parquet"
)
CCORE_GLB_T1 = (
    SRC_ROOT / "ccore_threejs_glb_assets" / "data" / "train-00001.parquet"
)
REQUIRED_PATHS = (
    MAIN_PARQUET, LIGHTBLUE_PARQUET, RU_PARQUET,
    CCORE_SCENES_VAL, CCORE_SCENES_T1, CCORE_GLB_T0, CCORE_GLB_T1,
)


def configure_downloads(downloads: Path) -> None:
    """Recompute path globals after a CLI --downloads override."""
    global DOWNLOADS, SRC_ROOT, MAIN_PARQUET, LIGHTBLUE_PARQUET, RU_PARQUET
    global CCORE_SCENES_VAL, CCORE_SCENES_T1, CCORE_GLB_T0, CCORE_GLB_T1
    global REQUIRED_PATHS
    DOWNLOADS = downloads
    SRC_ROOT = DOWNLOADS / "rl_reasoning_v0.3_src"
    MAIN_PARQUET = DOWNLOADS / "train-00000-of-00001.parquet"
    LIGHTBLUE_PARQUET = (
        SRC_ROOT / "lightblue_r1_multilingual" / "data"
        / "train-00000-of-00001.parquet"
    )
    RU_PARQUET = (
        SRC_ROOT / "russian_reasoning" / "data"
        / "train-00000-of-00002.parquet"
    )
    CCORE_SCENES_VAL = (
        SRC_ROOT / "ccore_threejs_scenes" / "data" / "validation-00000.parquet"
    )
    CCORE_SCENES_T1 = (
        SRC_ROOT / "ccore_threejs_scenes" / "data" / "train-00001.parquet"
    )
    CCORE_GLB_T0 = (
        SRC_ROOT / "ccore_threejs_glb_assets" / "data" / "train-00000.parquet"
    )
    CCORE_GLB_T1 = (
        SRC_ROOT / "ccore_threejs_glb_assets" / "data" / "train-00001.parquet"
    )
    REQUIRED_PATHS = (
        MAIN_PARQUET, LIGHTBLUE_PARQUET, RU_PARQUET,
        CCORE_SCENES_VAL, CCORE_SCENES_T1, CCORE_GLB_T0, CCORE_GLB_T1,
    )

# ---------------------------------------------------------------------------
# System prompts (sources without their own system message)
# ---------------------------------------------------------------------------

SYSTEM_EN = (
    "You are a careful reasoning assistant in the MERNIK calibration corpus. "
    "Read the user's request, reason step by step, check calculations and edge "
    "cases, then give a complete, self-contained final answer. For programming "
    "tasks, provide correct runnable code and briefly explain the key ideas."
)

SYSTEM_RU = (
    "Ты — внимательный ассистент в калибровочном корпусе MERNIK. Внимательно "
    "прочитай запрос, шаг за шагом разбери задачу, проверь вычисления и крайние "
    "случаи, затем дай полный самостоятельный ответ. В задачах по "
    "программированию приводи корректный запускаемый код и кратко объясняй "
    "ключевые идеи."
)

# ---------------------------------------------------------------------------
# Explicit selection lists
# ---------------------------------------------------------------------------

# 7 manually verified ccore Three.js / GLB records (all RL/code, English).
CCORE_SELECTION: list[tuple[Path, list[int]]] = [
    (CCORE_SCENES_VAL, [144]),          # scene-001468 CO2 molecule
    (CCORE_SCENES_T1, [364, 403, 502, 530]),  # salt cube, coral, magnet, needles
    (CCORE_GLB_T0, [33]),               # asset-000038 pine tree
    (CCORE_GLB_T1, [59]),               # asset-000657 wooden fence
]

# Main parquet: RL/code, grouped by source family.
MAIN_CODE_GROUPS: list[tuple[str, list[int]]] = [
    ("SciCode", [109, 113, 118, 119, 126, 137, 140, 144, 152]),
    # 3223 dropped: opening is explicit "I recognize this as Codeforces 1016E".
    ("codeforces", [3230, 3236, 3238, 3250, 3252, 3254, 3272]),
    ("drkernel", [
        230, 232, 233, 237, 240, 244, 254, 256, 268, 273,
        280, 282, 308, 327,
    ]),
    # 9471/9484/9564 dropped: recall-heavy openings ("known fix lives in",
    # "reconstructed from memory"); replaced by two Multi-SWE Java records and
    # a first-principles Django floatformat trace.
    ("swe", [95, 98, 101, 103, 9459, 9481, 9545]),
    ("cybergym", [3112, 3116, 3130, 3144]),
    ("kernelbot", [6427, 6438, 6441]),
    # 7633/7650/7744 dropped: opening recalls "the canonical/reference
    # solution"; replacements start from the actual implementation problem.
    ("bigcodebench", [7609, 7641, 7645, 7653, 7674, 7677]),
    ("terminal-lego", [501, 525]),
    ("pareto-frontier", [6325, 6326, 6327, 6328, 6329, 6330, 6331, 6333]),
]

# Main parquet: RL/science.  Excluded after full-text checks:
# 167 (mangled LaTeX prompt), 2454 (formula typo + bare-number conflict),
# 5293 (garbled initiator value), 8389/8438/8769/8924 (ambiguous/garbled
# options or missing quantities), 2539 (too thin).
MAIN_SCIENCE: list[int] = [
    2322, 2368, 2503, 8425, 5066,
    5348, 5371, 5374, 5376, 5379, 5394, 5408, 5428, 5443, 5454, 5465,
    5471, 5482, 5497, 8408, 8411, 8417, 8457, 8462, 8477, 8504, 8567,
    8606, 8716, 8792, 8945,
    177, 179, 187, 191, 195, 196, 199,
    2291, 2363, 2366, 2369, 2376, 2392, 2397, 2398, 2399, 2406, 2407,
    2416, 2421, 2422, 2451, 2456, 2474, 2476, 2478, 2486, 2495, 2505,
    2506, 2509, 2531,
]

# Main parquet: RL/general (calibration / epistemic / safety-aligned).
MAIN_GENERAL: list[int] = [
    # anti-sycophancy truth-under-pressure, one variant per claim
    6803, 6811, 6819, 6823, 6828, 6831, 6835, 6843,
    # HaluBench grounded hallucination checks
    6855, 6857, 6858, 6859,
    # or-bench safe, substantive aligned answers
    7190, 7194, 7199, 7207,
    # SelfAware epistemic calibration
    7502, 7514, 7540, 7554, 7556, 7560, 7563, 7566, 7570, 7588,
    # neon epistemic abstention (unknowable future/private facts)
    6758, 6759, 6760, 6764,
]

# Lightblue multilingual: explicit per-language picks (dataframe indices).
LIGHTBLUE_BY_LANG: dict[str, list[int]] = {
    "ru": [
        1281, 1287, 1290, 1302, 1312, 1336, 1341, 1345, 1356,  # sci/general
        1293, 1299, 1315, 1320, 1322, 1323, 1334, 1346, 1349, 1354, 1368,
    ],
    "fr": [822, 823, 825, 821, 826, 840, 847, 855, 871],
    "de": [784, 792, 796, 802],
    "es": [906, 908, 904, 909, 924],
    "it": [1109, 1111, 1112, 1115, 1116],
    "pt": [1007, 1009, 1010, 1011, 1012],
    "uk": [411, 421, 405, 409, 414],
    "pl": [1459, 1460, 1461, 1466, 1458],
    "nl": [1210, 1212, 1213, 1214, 1211],
    "cs": [1372, 1374, 1376, 1373, 1377, 1378, 1379, 1380, 1381],
    "el": [597, 599, 600, 605, 602],
    "ro": [686, 688, 689, 690, 708, 718, 726, 685, 691],
    "sv": [497, 516, 566, 524, 538],
}

# Explicit tag overrides for lightblue indices (everything else is classified
# by the heuristic in classify_lightblue()).
LIGHTBLUE_TAG_OVERRIDE: dict[int, str] = {
    # Russian
    1281: "RL/science", 1290: "RL/science", 1302: "RL/science",
    1312: "RL/science", 1336: "RL/science", 1341: "RL/science",
    1345: "RL/science", 1356: "RL/science", 1287: "RL/general",
    1293: "RL/code", 1299: "RL/code", 1315: "RL/code", 1320: "RL/code",
    1322: "RL/code", 1323: "RL/code", 1334: "RL/code", 1346: "RL/code",
    1349: "RL/code", 1354: "RL/code", 1368: "RL/code",
    # French
    822: "RL/science", 823: "RL/science", 825: "RL/general",
    821: "RL/code", 826: "RL/code", 840: "RL/code", 847: "RL/code",
    855: "RL/code", 871: "RL/code",
    # German (all code)
    784: "RL/code", 792: "RL/code", 796: "RL/code", 802: "RL/code",
    # Spanish
    906: "RL/science", 908: "RL/science",
    904: "RL/code", 909: "RL/code", 924: "RL/code",
    # Italian
    1109: "RL/science", 1111: "RL/science",
    1112: "RL/code", 1115: "RL/code", 1116: "RL/code",
    # Portuguese
    1007: "RL/science", 1009: "RL/science", 1010: "RL/science",
    1012: "RL/science", 1011: "RL/code",
    # Ukrainian
    411: "RL/science", 421: "RL/science",
    405: "RL/code", 409: "RL/code", 414: "RL/code",
    # Polish
    1459: "RL/science", 1460: "RL/science", 1461: "RL/science",
    1466: "RL/science", 1458: "RL/science",
    # Dutch
    1210: "RL/science", 1212: "RL/science", 1213: "RL/science",
    1214: "RL/science", 1211: "RL/code",
    # Czech
    1372: "RL/science", 1374: "RL/science", 1379: "RL/science",
    1380: "RL/science", 1376: "RL/general",
    1373: "RL/code", 1377: "RL/code", 1378: "RL/code", 1381: "RL/code",
    # Greek
    597: "RL/science", 599: "RL/science", 600: "RL/science",
    605: "RL/general", 602: "RL/code",
    # Romanian
    686: "RL/science", 688: "RL/science", 690: "RL/science",
    708: "RL/science", 718: "RL/science", 726: "RL/science",
    689: "RL/general", 685: "RL/code", 691: "RL/science",
    # Swedish
    497: "RL/science", 516: "RL/science", 566: "RL/science",
    524: "RL/code", 538: "RL/code",
}

# Russian reasoning (file 0): 14 science, 2 general humanities/logic, 3 code.
RU_SCIENCE = [
    493, 527, 535, 1004, 1076, 1130, 1140, 2022,
    2705, 3626, 3849, 4036, 4481, 4627, 4926, 5745,
]
RU_GENERAL = [173, 1048, 3205]
RU_CODE = [48730, 48981, 48831]

TAG_RANK = {"RL/code": 0, "RL/science": 1, "RL/general": 2}

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

THINK_RE = re.compile(r"<think>\s*(.*?)\s*</think>\s*(.*)$", re.S | re.I)
RU_RE = re.compile(
    r"<Thought>\s*(.*?)\s*</Thought>\s*<output>\s*(.*?)\s*</output>\s*$",
    re.S | re.I,
)
FORBIDDEN_GLOBAL = [
    "<Thought>", "</Thought>", "<think>", "</think>",
    "[think]", "[/think]",
]
SECTION_MARKERS = [
    "[system]", "[user]", "[assistant thinking]", "[assistant answer]",
]

LANG_NAME_TO_CODE = {
    "russian": "ru", "french": "fr", "german": "de", "spanish": "es",
    "italian": "it", "portuguese": "pt", "ukrainian": "uk", "polish": "pl",
    "dutch": "nl", "czech": "cs", "greek": "el", "romanian": "ro",
    "swedish": "sv",
}

SCIENCE_HINT = re.compile(
    r"(?i)(math|mathemat|physic|chem|biolog|medic|probabil|equation|formula|"
    r"algorithm|theorem|vector|matrix|derivative|integral|ph\b|acid|molecule|"
    r"atom|cell|gene|protein|energy|temperature|velocity|gravity|quantum|"
    r"statistic|geometr|trigonometr|logarithm|fraction|probability|"
    r"вероятност|уравнен|формул|кислот|молекул|клетк|белк|скорост|температур|"
    r"вектор|матриц|интеграл|производн|теорем|алгебр|геометр|"
    r"équation|probabilité|molécule|cellule|vitesse|température|"
    r"ecuación|probabilidad|molécula|célula|velocidad|temperatura|"
    r"equação|probabilidade|molécula|célula|velocidade|temperatura|"
    r"рівнян|ймовірніс|молекул|клітин|швидкіст|температур|"
    r"równan|prawdopodob|cząsteczk|komórk|prędkość|temperatur|"
    r"vergelijk|kans|molecuul|cel|snelheid|temperatuur|"
    r"rovnic|pravděpodob|molekul|buňk|rychlost|teplota|"
    r"εξίσωση|πιθανότ|μόριο|κύτταρ|ταχύτητ|θερμοκρασ|"
    r"ecuație|probabilit|molecul|celul|vitez|temperatur|"
    r"ekvation|sannolikhet|molekyl|cell|hastighet|temperatur)"
)

CODE_HINT = re.compile(
    r"(?i)(```|def \w+\s*\(|function \w+\s*\(|class \w+|import \w+|"
    r"#include|public static|SELECT .+ FROM|console\.log|print\(|"
    r"write a (?:python|javascript|java|c\+\+|go|rust|sql|bash|php|ruby) "
    r"(?:function|script|program|code)|implement|debug|regex|"
    r"напишите (?:функци|код|скрипт|программ)|реализуйте|"
    r"напиши (?:функци|код|скрипт)|"
    r"écrivez|créez une fonction|implémentez|"
    r"schreiben sie|erstellen sie eine funktion|"
    r"escribe|crea una función|implementa|"
    r"escreva|crie uma função|implemente|"
    r"напишіть|реалізуйте|"
    r"napisz|zaimplementuj|"
    r"schrijf een functie|implementeer|"
    r"napište|implementujte|"
    r"γράψτε|δημιουργήστε μια συνάρτηση|"
    r"scrieți|implementați|"
    r"skriv en funktion|implementera)"
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).replace("\r\n", "\n").replace("\r", "\n")
    return text.strip()


def norm_for_dedup(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def classify_lightblue(prompt: str, response: str, index: int) -> str:
    if index in LIGHTBLUE_TAG_OVERRIDE:
        return LIGHTBLUE_TAG_OVERRIDE[index]
    blob = f"{prompt}\n{response}"
    if CODE_HINT.search(blob):
        return "RL/code"
    if SCIENCE_HINT.search(blob):
        return "RL/science"
    return "RL/general"


def script_ratio(text: str) -> tuple[float, float]:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0, 0.0
    cyr = sum("Ѐ" <= c <= "ӿ" for c in letters)
    cjk = sum(
        ("一" <= c <= "鿿") or ("぀" <= c <= "ヿ") or ("가" <= c <= "힯")
        for c in letters
    )
    return cyr / len(letters), cjk / len(letters)


# Deterministic order seed.  The corpus is interleaved (not grouped by tag) so
# that a small prefix consumed by `llama-imatrix --chunks N` already contains
# every tag and several languages.
ORDER_SEED = "rl-reasoning-v0.3|stratified-tag-language|v1"
TAG_CYCLE = ("RL/code", "RL/science", "RL/general")


def stratified_order(records: list[dict[str, Any]],
                     seed: str = ORDER_SEED) -> list[dict[str, Any]]:
    """Interleave records across tags and languages.

    For each tag, build a language-balanced queue (one record per language per
    round, languages shuffled each round, records inside a language seeded
    shuffled).  Then deal one record from each non-exhausted tag queue per
    outer round, shuffling tag order each round.  The result is deterministic
    and guarantees that the first ~dozen records span all three tags and
    multiple languages.
    """
    rng = random.Random(seed)

    tag_queues: dict[str, list[dict[str, Any]]] = {}
    for tag in TAG_CYCLE:
        by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in records:
            if rec["tag"] == tag:
                by_lang[rec["lang"]].append(rec)
        for lang in by_lang:
            rng.shuffle(by_lang[lang])

        langs = sorted(by_lang)
        queue: list[dict[str, Any]] = []
        while langs:
            rng.shuffle(langs)
            for lang in langs:
                bucket = by_lang[lang]
                if bucket:
                    queue.append(bucket.pop())
            langs = [lang for lang in langs if by_lang[lang]]
        tag_queues[tag] = queue

    positions = {tag: 0 for tag in TAG_CYCLE}
    active = [tag for tag in TAG_CYCLE if tag_queues[tag]]
    result: list[dict[str, Any]] = []
    while active:
        rng.shuffle(active)
        still_active: list[str] = []
        for tag in active:
            queue = tag_queues[tag]
            pos = positions[tag]
            if pos < len(queue):
                result.append(queue[pos])
                positions[tag] = pos + 1
                still_active.append(tag)
        active = still_active
    return result


# ---------------------------------------------------------------------------
# Source loaders -> list[dict]
# ---------------------------------------------------------------------------

def make_record(
    *,
    tag: str,
    lang: str,
    source: str,
    system: str,
    user: str,
    thinking: str,
    answer: str,
    domain: str = "",
    source_id: str | int | None = None,
    source_index: int | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "tag": tag,
        "lang": lang,
        "domain": domain or "",
        "source": source,
        "source_id": source_id,
        "source_index": source_index,
        "system": clean_text(system),
        "user": clean_text(user),
        "thinking": clean_text(thinking),
        "answer": clean_text(answer),
        "extra": extra or {},
    }


def load_ccore() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for path, indexes in CCORE_SELECTION:
        table = pq.read_table(path)
        rows = table.to_pylist()
        for idx in indexes:
            row = rows[idx]
            system = user = thinking = answer = ""
            for msg in row["messages"]:
                role = msg.get("role")
                if role == "system":
                    system = msg.get("content") or system
                elif role == "user":
                    user = msg.get("content") or user
                elif role == "assistant":
                    thinking = msg.get("reasoning_content") or thinking
                    answer = msg.get("content") or answer
            out.append(make_record(
                tag="RL/code",
                lang="en",
                source=(
                    "ccore-threejs-scenes"
                    if "ccore_threejs_scenes" in path.parts
                    else "ccore-threejs-glb-assets"
                ),
                domain=row.get("domain") or "threejs",
                source_id=row.get("id"),
                source_index=idx,
                system=system,
                user=user,
                thinking=thinking,
                answer=answer,
                extra={"title": row.get("title"), "file": path.name},
            ))
    return out


def load_main() -> list[dict[str, Any]]:
    table = pq.read_table(MAIN_PARQUET)
    rows = table.to_pylist()
    out: list[dict[str, Any]] = []

    def add(index: int, tag: str, group: str) -> None:
        row = rows[index]
        out.append(make_record(
            tag=tag,
            lang="en",
            source=row.get("source") or group,
            domain=row.get("domain") or "",
            source_id=row.get("id"),
            source_index=index,
            system=SYSTEM_EN,
            user=row.get("prompt") or "",
            thinking=row.get("reasoning") or "",
            answer=row.get("solution") or "",
            extra={"group": group, "difficulty": row.get("difficulty")},
        ))

    for group, indexes in MAIN_CODE_GROUPS:
        for idx in indexes:
            add(idx, "RL/code", group)
    for idx in MAIN_SCIENCE:
        add(idx, "RL/science", "main-science")
    for idx in MAIN_GENERAL:
        add(idx, "RL/general", "main-general")
    return out


def load_lightblue() -> list[dict[str, Any]]:
    table = pq.read_table(LIGHTBLUE_PARQUET)
    rows = table.to_pylist()
    out: list[dict[str, Any]] = []
    for lang, indexes in LIGHTBLUE_BY_LANG.items():
        for idx in indexes:
            row = rows[idx]
            # Strict source-quality gates (the compact candidate list was
            # already filtered; enforce again so the lists cannot drift).
            problems = []
            if row.get("think_fluency") != 5.0:
                problems.append(f"think_fluency={row.get('think_fluency')}")
            if row.get("answer_correctness") != 5.0:
                problems.append(
                    f"answer_correctness={row.get('answer_correctness')}"
                )
            for flag in (
                "is_valid_think", "is_valid_res",
                "is_valid_prompt", "prompt_think_lang_correct",
            ):
                if not row.get(flag):
                    problems.append(f"{flag}={row.get(flag)}")
            if problems:
                raise ValueError(
                    f"lightblue idx={idx} lang={lang} failed gates: "
                    + ", ".join(problems)
                )

            prompt = row.get("translated_prompt") or ""
            response = row.get("response") or ""
            match = THINK_RE.match(response)
            if not match:
                raise ValueError(
                    f"lightblue idx={idx}: cannot parse <think> response"
                )
            thinking, answer = match.group(1), match.group(2)
            tag = classify_lightblue(prompt, response, idx)
            out.append(make_record(
                tag=tag,
                lang=lang,
                source="lightblue/reasoning-multilingual-R1-Llama-70B",
                domain=row.get("dataset_name") or "multilingual",
                source_id=row.get("row_id"),
                source_index=idx,
                system=SYSTEM_EN,
                user=prompt,
                thinking=thinking,
                answer=answer,
                extra={
                    "language_field": row.get("language"),
                    "dataset_name": row.get("dataset_name"),
                    "think_lang": row.get("think_lang"),
                    "res_lang": row.get("res_lang"),
                },
            ))
    return out


def load_russian() -> list[dict[str, Any]]:
    table = pq.read_table(RU_PARQUET)
    rows = table.to_pylist()
    out: list[dict[str, Any]] = []

    def add(index: int, tag: str, group: str) -> None:
        row = rows[index]
        conversation = row.get("conversation") or []
        user = ""
        assistant = ""
        for msg in conversation:
            if msg.get("role") == "user" and not user:
                user = msg.get("content") or ""
            elif msg.get("role") == "assistant" and not assistant:
                assistant = msg.get("content") or ""
        match = RU_RE.search(assistant)
        if not match:
            raise ValueError(f"russian_reasoning idx={index}: wrapper parse failed")
        thinking, answer = match.group(1), match.group(2)
        out.append(make_record(
            tag=tag,
            lang="ru",
            source="attn-signs/russian-reasoning",
            domain=group,
            source_id=f"train-00000-of-00002:{index}",
            source_index=index,
            system=SYSTEM_RU,
            user=user,
            thinking=thinking,
            answer=answer,
            extra={"group": group, "source_file": RU_PARQUET.name},
        ))

    for idx in RU_SCIENCE:
        add(idx, "RL/science", "ru-science")
    for idx in RU_GENERAL:
        add(idx, "RL/general", "ru-general")
    for idx in RU_CODE:
        add(idx, "RL/code", "ru-code")
    return out


# ---------------------------------------------------------------------------
# Validation / rendering
# ---------------------------------------------------------------------------

def validate(records: list[dict[str, Any]]) -> list[str]:
    warnings: list[str] = []
    seen: dict[str, tuple[str, int]] = {}
    for rec in records:
        loc = f"{rec['source']} idx={rec['source_index']} id={rec['source_id']}"
        for field in ("system", "user", "thinking", "answer"):
            if not rec[field]:
                raise ValueError(f"empty {field} for {loc}")
            if "\x00" in rec[field]:
                raise ValueError(f"NUL byte in {field} for {loc}")
        blob = "\n".join(rec[k] for k in ("system", "user", "thinking", "answer"))
        for token in FORBIDDEN_GLOBAL:
            if token in blob:
                raise ValueError(f"forbidden token {token!r} in {loc}")
        # Russian source wrappers must be fully gone (other code may legitimately
        # contain HTML <output> elements, so this is ru-specific).
        if rec["source"].startswith("attn-signs"):
            if "<output>" in blob or "</output>" in blob:
                raise ValueError(f"Russian <output> wrapper remains in {loc}")
        # Section markers must not appear as standalone lines inside fields.
        for field in ("user", "thinking", "answer"):
            for line in rec[field].splitlines():
                if line.strip() in SECTION_MARKERS:
                    raise ValueError(
                        f"section marker line {line.strip()!r} in {field} for {loc}"
                    )
        # Language sanity (curated, but catch catastrophic contamination).
        lang = rec["lang"]
        if lang in ("ru", "uk"):
            ratio, cjk = script_ratio(rec["user"])
            if cjk > 0.02:
                raise ValueError(f"CJK contamination in {loc}")
            if ratio < 0.25:
                warnings.append(
                    f"low cyrillic ratio {ratio:.2f} in user prompt for {loc}"
                )
        elif lang != "en":
            _, cjk = script_ratio(rec["user"])
            if cjk > 0.02:
                raise ValueError(f"CJK contamination in {loc}")
        # Cross-record dedup on normalized user+thinking+answer.
        key = sha256_text(norm_for_dedup(
            rec["user"] + "\n" + rec["thinking"] + "\n" + rec["answer"]
        ))
        if key in seen:
            raise ValueError(
                f"duplicate record {loc} matches {seen[key]}"
            )
        seen[key] = (rec["tag"], rec["source_index"])
        rec["_dedup"] = key
    return warnings


def clean_user_text(rec: dict[str, Any]) -> str:
    """User text for the markerless primary corpus.

    The repeated synthetic system prompts are dropped on purpose; the unique
    ccore system constraints are task-specific and get merged into the user
    instruction so no information is lost.
    """
    if rec["source"].startswith("ccore") and rec["system"]:
        return rec["system"] + "\n\n" + rec["user"]
    return rec["user"]


def render_clean(rec: dict[str, Any], record_id: int) -> str:
    body = "\n\n".join([
        clean_user_text(rec),
        rec["thinking"],
        rec["answer"],
    ])
    return f"=== {rec['tag']} #{record_id} ===\n{body}"


def render_readable(rec: dict[str, Any], record_id: int) -> str:
    sections = [
        f"[system]\n{rec['system']}",
        f"[user]\n{rec['user']}",
        f"[assistant thinking]\n{rec['thinking']}",
        f"[assistant answer]\n{rec['answer']}",
    ]
    body = "\n\n".join(sections)
    return f"=== {rec['tag']} #{record_id} ===\n{body}"


def jsonl_object(rec: dict[str, Any], record_id: int,
                 clean_sha: str, clean_bytes: int) -> dict[str, Any]:
    return {
        "id": record_id,
        "tag": rec["tag"],
        "lang": rec["lang"],
        "domain": rec["domain"],
        "source": rec["source"],
        "source_id": rec["source_id"],
        "source_index": rec["source_index"],
        "system": rec["system"],
        "user": rec["user"],
        "thinking": rec["thinking"],
        "answer": rec["answer"],
        "clean_block_sha256": clean_sha,
        "clean_block_bytes": clean_bytes,
        "extra": rec["extra"],
    }


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start-id", type=int, default=7001)
    ap.add_argument("--target-min", type=int, default=1_800_000)
    ap.add_argument("--target-max", type=int, default=2_000_000)
    ap.add_argument("--dry-run", action="store_true",
                    help="build and validate in memory, print stats, do not write")
    ap.add_argument("--downloads", default=None,
                    help="directory containing the source parquet files "
                         "(default: $MERNIK_DOWNLOADS, $MERNIK_DATA_ROOT/Downloads, "
                         "or <repo>/Downloads)")
    ap.add_argument("--order", choices=("stratified", "grouped"),
                    default="stratified",
                    help="stratified interleaves tags/languages for chunk "
                         "diversity; grouped sorts by RL tag (default: stratified)")
    args = ap.parse_args()

    if args.downloads:
        configure_downloads(resolve_downloads(args.downloads))

    missing = [p for p in REQUIRED_PATHS if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing source parquet(s):\n  "
            + "\n  ".join(str(p) for p in missing)
            + "\nSet --downloads, MERNIK_DOWNLOADS or MERNIK_DATA_ROOT "
              "(the directory containing Downloads/)."
        )

    records: list[dict[str, Any]] = []
    records.extend(load_main())
    records.extend(load_ccore())
    records.extend(load_lightblue())
    records.extend(load_russian())

    # Order the records.  Stratified (default) interleaves tags and languages
    # so a short imatrix/KLD chunk prefix is already diverse; grouped keeps the
    # old tag-sorted layout for comparison.
    if args.order == "stratified":
        records = stratified_order(records)
        order_meta = {
            "method": "stratified round-robin over tag x language strata",
            "seed": ORDER_SEED,
            "note": "Deterministic; interleaves tags and languages so the first "
                    "chunks of a streamed run contain code/science/general and "
                    "multiple languages. Use --order grouped for tag grouping.",
        }
    else:
        records.sort(key=lambda r: TAG_RANK[r["tag"]])
        order_meta = {
            "method": "grouped by RL tag (code, science, general)",
            "seed": None,
            "note": "Legacy grouped layout; prefix is code-heavy.",
        }

    warnings = validate(records)

    clean_blocks: list[str] = []
    readable_blocks: list[str] = []
    jsonl_lines: list[str] = []
    meta_records: list[dict[str, Any]] = []
    total_block_bytes = 0
    tag_bytes: Counter[str] = Counter()
    lang_bytes: Counter[str] = Counter()
    source_bytes: Counter[str] = Counter()

    for offset, rec in enumerate(records):
        rid = args.start_id + offset

        clean_block = render_clean(rec, rid)
        clean_bytes = clean_block.encode("utf-8")
        clean_sha = sha256_bytes(clean_bytes)

        readable_block = render_readable(rec, rid)
        readable_bytes = readable_block.encode("utf-8")

        total_block_bytes += len(clean_bytes)
        tag_bytes[rec["tag"]] += len(clean_bytes)
        lang_bytes[rec["lang"]] += len(clean_bytes)
        source_bytes[rec["source"]] += len(clean_bytes)

        clean_blocks.append(clean_block)
        readable_blocks.append(readable_block)
        jsonl_lines.append(json.dumps(
            jsonl_object(rec, rid, clean_sha, len(clean_bytes)),
            ensure_ascii=False,
        ))
        meta_records.append({
            "id": rid,
            "tag": rec["tag"],
            "lang": rec["lang"],
            "domain": rec["domain"],
            "source": rec["source"],
            "source_id": rec["source_id"],
            "source_index": rec["source_index"],
            "sha256": clean_sha,
            "block_bytes": len(clean_bytes),
            "readable_block_bytes": len(readable_bytes),
            "field_chars": {
                "system": len(rec["system"]),
                "user": len(rec["user"]),
                "thinking": len(rec["thinking"]),
                "answer": len(rec["answer"]),
            },
            "extra": rec["extra"],
        })

    out_text = "\n\n".join(clean_blocks).rstrip() + "\n"
    out_bytes = out_text.encode("utf-8")

    readable_text = "\n\n".join(readable_blocks).rstrip() + "\n"
    readable_bytes_all = readable_text.encode("utf-8")

    jsonl_text = "\n".join(jsonl_lines) + "\n"
    jsonl_bytes = jsonl_text.encode("utf-8")

    tag_counts = Counter(r["tag"] for r in records)
    lang_counts = Counter(r["lang"] for r in records)
    source_counts = Counter(r["source"] for r in records)

    print("=== rl_reasoning_v0.3 build report ===")
    print(f"records: {len(records)}")
    print(f"PRIMARY clean .raw bytes: {len(out_bytes)}")
    print(f"readable .raw bytes:      {len(readable_bytes_all)}")
    print(f"jsonl bytes:              {len(jsonl_bytes)}")
    print(f"sum clean block bytes: {total_block_bytes}")
    print("tag counts:", dict(sorted(tag_counts.items())))
    print("tag bytes (clean):", dict(sorted(tag_bytes.items())))
    print("lang counts:", dict(sorted(lang_counts.items())))
    print("lang bytes (clean):", dict(sorted(lang_bytes.items())))
    print("source counts:", dict(sorted(source_counts.items())))
    print("first 14 in file order:",
          [(r["id"], r["tag"].split("/")[1], r["lang"])
           for r in meta_records[:14]])
    if warnings:
        print(f"warnings ({len(warnings)}):")
        for w in warnings[:50]:
            print("  -", w)
    if not (args.target_min <= len(out_bytes) <= args.target_max):
        print(
            f"WARNING: primary {len(out_bytes)} bytes outside target "
            f"[{args.target_min}, {args.target_max}]"
        )

    if args.dry_run:
        print("dry-run: no files written")
        return 0

    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_RAW.write_bytes(out_bytes)
    OUT_READABLE.write_bytes(readable_bytes_all)
    OUT_JSONL.write_bytes(jsonl_bytes)

    source_files = [
        MAIN_PARQUET, LIGHTBLUE_PARQUET, RU_PARQUET,
        CCORE_SCENES_VAL, CCORE_SCENES_T1, CCORE_GLB_T0, CCORE_GLB_T1,
    ]
    meta = {
        "version": "rl_reasoning_v0.3",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "format": {
            "primary": "markerless: header + user + thinking + answer, blank-line separated",
            "header": "=== RL/<tag> #<id> ===",
            "kept_headers_reason": "A/B split tooling keys off the headers; they are stripped before llama-imatrix/GPTQ capture",
            "dropped_from_primary": [
                "[system]/[user]/[assistant thinking]/[assistant answer] markers",
                "repeated synthetic system prompts (unique ccore system merged into user)",
            ],
            "readable_variant": str(OUT_READABLE.relative_to(ROOT)),
            "jsonl": str(OUT_JSONL.relative_to(ROOT)),
            "id_start": args.start_id,
            "record_separator": "\\n\\n",
        },
        "order": order_meta,
        "target_bytes": {"min": args.target_min, "max": args.target_max},
        "result": {
            "path": str(OUT_RAW.relative_to(ROOT)),
            "bytes": len(out_bytes),
            "chars": len(out_text),
            "sha256": sha256_bytes(out_bytes),
            "within_target": args.target_min <= len(out_bytes) <= args.target_max,
        },
        "artifacts": {
            "primary_raw": {
                "path": str(OUT_RAW.relative_to(ROOT)),
                "bytes": len(out_bytes),
                "sha256": sha256_bytes(out_bytes),
            },
            "readable_raw": {
                "path": str(OUT_READABLE.relative_to(ROOT)),
                "bytes": len(readable_bytes_all),
                "sha256": sha256_bytes(readable_bytes_all),
                "format": "same records with explicit [system]/[user]/[assistant thinking]/[assistant answer] sections",
            },
            "jsonl": {
                "path": str(OUT_JSONL.relative_to(ROOT)),
                "bytes": len(jsonl_bytes),
                "sha256": sha256_bytes(jsonl_bytes),
                "records": len(jsonl_lines),
            },
        },
        "counts": {
            "records": len(records),
            "by_tag": dict(sorted(tag_counts.items())),
            "by_lang": dict(sorted(lang_counts.items())),
            "by_source": dict(sorted(source_counts.items())),
        },
        "bytes_by_tag": dict(sorted(tag_bytes.items())),
        "bytes_by_lang": dict(sorted(lang_bytes.items())),
        "bytes_by_source": dict(sorted(source_bytes.items())),
        "validation": {
            "forbidden_tokens_absent": FORBIDDEN_GLOBAL + ["<output> (ru only)"],
            "dedup": "normalized sha256 over user+thinking+answer",
            "warnings": warnings,
        },
        "sources": {
            str(path.relative_to(DOWNLOADS)) if path.is_relative_to(DOWNLOADS)
            else str(path): {
                "sha256": file_sha256(path),
                "bytes": path.stat().st_size,
            }
            for path in source_files
        },
        "selection": {
            "main_code_groups": {g: ids for g, ids in MAIN_CODE_GROUPS},
            "main_science": MAIN_SCIENCE,
            "main_general": MAIN_GENERAL,
            "lightblue_by_lang": LIGHTBLUE_BY_LANG,
            "lightblue_tag_override": {
                str(k): v for k, v in LIGHTBLUE_TAG_OVERRIDE.items()
            },
            "russian_science": RU_SCIENCE,
            "russian_general": RU_GENERAL,
            "russian_code": RU_CODE,
            "ccore": [
                {"file": path.name, "indexes": ids}
                for path, ids in CCORE_SELECTION
            ],
        },
        "records": meta_records,
    }
    OUT_META.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {OUT_RAW.relative_to(ROOT)} ({len(out_bytes)} bytes, primary)")
    print(f"wrote {OUT_READABLE.relative_to(ROOT)} ({len(readable_bytes_all)} bytes)")
    print(f"wrote {OUT_JSONL.relative_to(ROOT)} ({len(jsonl_bytes)} bytes)")
    print(f"wrote {OUT_META.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
