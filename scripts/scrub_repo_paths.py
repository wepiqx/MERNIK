#!/usr/bin/env python3
"""Preview or scrub personal absolute paths in a repository file manifest.

The default is a dry run. Pass --write to apply changes. Repository paths
become paths relative to each Python file or repository-relative data paths;
mounted data paths use MERNIK_DATA_ROOT or MERNIK_MIXED_ROOT.
"""

import argparse
import ast
import os
import re
import stat
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
MNT_VSIO = "/mnt/" + "Vsio"
MNT_MIXED = "/mnt/" + "mixed"
REPO_MOUNT = MNT_VSIO + "/MERNIK"
HOME_PREFIX = "/" + "home/"
USERS_PREFIX = "/" + "Users/"
PREFIX = re.compile(
    "|".join(map(re.escape, (REPO_MOUNT, MNT_VSIO, MNT_MIXED))) +
    "|" + re.escape(HOME_PREFIX) + r"[^/\\\s\"']+|" +
    re.escape(USERS_PREFIX) + r"[^/\\\s\"']+"
)
PATH_TOKEN = re.compile(r"/(?:mnt|home|Users)/[^\s\"'\\,}\]);|&]+")
PY_LITERAL = re.compile(r"""(?P<q>["'])(?P<path>/[^"'{}\s\\]+)(?P=q)""")


def resolve_manifest_entry(root: Path, entry: str) -> Path:
    rel = Path(entry)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"manifest entry must be a safe relative path: {entry!r}")
    path = (root / rel).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"manifest entry escapes repository root: {entry!r}")
    if not path.is_file():
        raise FileNotFoundError(f"manifest entry is not a file: {entry!r}")
    return path


def split_personal_path(value: str) -> tuple[str, str]:
    """Return (repo-relative, external-relative); exactly one is non-empty."""
    if value == REPO_MOUNT:
        return ".", ""
    for prefix in (REPO_MOUNT + "/",):
        if value.startswith(prefix):
            return value[len(prefix):], ""

    match = PREFIX.match(value)
    if not match:
        return "", ""

    prefix = match.group(0)
    suffix = value[len(prefix):].lstrip("/")
    if prefix == MNT_VSIO and suffix.startswith("MERNIK/"):
        return suffix[len("MERNIK/"):], ""
    if prefix == MNT_VSIO and suffix == "MERNIK":
        return ".", ""
    if prefix.startswith(HOME_PREFIX) or prefix.startswith(USERS_PREFIX):
        if suffix.startswith("MERNIK/"):
            return suffix[len("MERNIK/"):], ""
        if suffix == "MERNIK":
            return ".", ""
        if not suffix:
            return "", "."
    if prefix in (MNT_VSIO, MNT_MIXED) and not suffix:
        return "", "."
    return "", suffix


def external_root_name(value: str) -> str:
    prefix_match = PREFIX.match(value)
    if not prefix_match:
        return "MERNIK_DATA_ROOT"
    prefix = prefix_match.group(0)
    if prefix == MNT_MIXED:
        return "MERNIK_MIXED_ROOT"
    if prefix.startswith(HOME_PREFIX) or prefix.startswith(USERS_PREFIX):
        return "HOME"
    return "MERNIK_DATA_ROOT"


def relative_path_expr(rel: str, manifest_rel: Path) -> str:
    depth = len(manifest_rel.parts) - 1
    return f"(Path(__file__).resolve().parents[{depth}] / {rel!r})"


def insert_imports(text: str, needed: set[str]) -> str:
    tree = ast.parse(text)
    present = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            present.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            present.add(f"{node.module}:{','.join(a.name for a in node.names)}")

    imports = []
    if "os" in needed and "os" not in present:
        imports.append("import os")
    if "Path" in needed and not any(
        item.startswith("pathlib:") and "Path" in item.split(":", 1)[1].split(",")
        for item in present
    ):
        imports.append("from pathlib import Path")
    if not imports:
        return text

    lines = text.splitlines(keepends=True)
    insert_at = 1 if lines and lines[0].startswith("#!") else 0
    doc = ast.get_docstring(tree, clean=False)
    if doc and tree.body and isinstance(tree.body[0], ast.Expr):
        insert_at = max(insert_at, tree.body[0].end_lineno or 0)
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            insert_at = max(insert_at, node.end_lineno or 0)
    lines.insert(insert_at, "\n".join(imports) + "\n")
    return "".join(lines)


def scrub_python(text: str, rel: Path) -> tuple[str, list[str]]:
    needed: set[str] = set()
    unresolved = []

    def replace(match: re.Match) -> str:
        repo_rel, external_rel = split_personal_path(match.group("path"))
        if not repo_rel and not external_rel:
            return match.group(0)
        if repo_rel:
            needed.add("Path")
            expr = relative_path_expr(repo_rel, rel)
        else:
            root_name = external_root_name(match.group("path"))
            needed.add("Path")
            if root_name == "HOME":
                expr = f'(Path.home() / {external_rel!r})'
            else:
                needed.add("os")
                expr = f'(Path(os.environ["{root_name}"]) / {external_rel!r})'
        return f"str({expr})"

    updated = PY_LITERAL.sub(replace, text)
    if needed:
        updated = insert_imports(updated, needed)
    for line_no, line in enumerate(updated.splitlines(), 1):
        if PATH_TOKEN.search(line):
            unresolved.append(f"line {line_no}")
    return updated, unresolved


def scrub_text(text: str, kind: str, rel: Path | None = None) -> tuple[str, list[str]]:
    unresolved = []

    def replace(match: re.Match) -> str:
        raw = match.group(0)
        token = raw.rstrip(".!?;:")
        punctuation = raw[len(token):]
        repo_rel, external_rel = split_personal_path(token)
        if repo_rel:
            if kind == "shell":
                replacement = "${MERNIK_ROOT}/" + repo_rel
                return shell_quote(replacement, text, match, unresolved) + punctuation
            return repo_rel + punctuation
        if external_rel:
            if kind == "shell":
                root_name = external_root_name(token)
                if root_name == "HOME":
                    replacement = "${HOME}/" + external_rel
                else:
                    replacement = f"${{{root_name}:?Set {root_name}}}/" + external_rel
                return shell_quote(replacement, text, match, unresolved) + punctuation
            root_name = external_root_name(token)
            prefix = "~" if root_name == "HOME" else f"${{{root_name}}}"
            return prefix + "/" + external_rel + punctuation
        return raw

    updated = PATH_TOKEN.sub(replace, text)
    for line_no, line in enumerate(updated.splitlines(), 1):
        if PATH_TOKEN.search(line):
            unresolved.append(f"line {line_no}")
    if kind == "shell" and updated != text:
        lines = updated.splitlines(keepends=True)
        depth = len(rel.parts) - 1 if rel else 1
        parent = "/".join([".."] * depth) or "."
        init = (
            f'MERNIK_ROOT="${{MERNIK_ROOT:-$(cd -- "$(dirname -- "$0")/{parent}" '
            '&& pwd)}"\n'
        )
        insert_at = 1 if lines and lines[0].startswith("#!") else 0
        lines.insert(insert_at, init)
        updated = "".join(lines)
    return updated, unresolved


def shell_quote(replacement: str, text: str, match: re.Match,
                unresolved: list[str]) -> str:
    before = text[match.start() - 1:match.start()]
    after = text[match.end():match.end() + 1]
    if before == "'" or after == "'":
        unresolved.append(f"line {text.count(chr(10), 0, match.start()) + 1}")
        return match.group(0)
    if before == '"' or after == '"':
        return replacement
    return f'"{replacement}"'


def atomic_write(path: Path, content: str) -> None:
    mode = stat.S_IMODE(path.stat().st_mode)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temp = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            stream.write(content)
        temp.chmod(mode)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path,
                        help="text file containing repository-relative paths")
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--write", action="store_true",
                        help="apply changes (default: report only)")
    parser.add_argument("--include-raw", action="store_true",
                        help="include .raw corpus files; review before using")
    args = parser.parse_args()

    root = args.root.resolve()
    entries = [line.strip() for line in args.manifest.read_text().splitlines() if line.strip()]
    unresolved_total = 0
    changes = []
    for entry in entries:
        path = resolve_manifest_entry(root, entry)
        rel = path.relative_to(root)
        if path.suffix == ".safetensors":
            print(f"SKIP {entry}: use scrub_safetensors_metadata.py")
            continue
        if path.suffix == ".raw" and not args.include_raw:
            print(f"SKIP {entry}: raw corpus excluded; pass --include-raw to review it")
            continue
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".py":
            updated, unresolved = scrub_python(text, rel)
        elif path.suffix == ".sh":
            updated, unresolved = scrub_text(text, "shell", rel)
        else:
            updated, unresolved = scrub_text(text, "text")
        if unresolved:
            unresolved_total += len(unresolved)
            print(f"REVIEW {entry}: personal paths remain at {', '.join(unresolved)}")
        if updated != text:
            changes.append((entry, path, updated))
    if args.write and unresolved_total:
        print("no files written: resolve all remaining paths and rerun")
        return 1
    for entry, path, updated in changes:
        if args.write:
            atomic_write(path, updated)
            print(f"SCRUBBED {entry}")
        else:
            print(f"WOULD SCRUB {entry}")
    print(f"{'updated' if args.write else 'would update'} {len(changes)} files; "
          f"{unresolved_total} unresolved path lines")
    return 1 if unresolved_total else 0


if __name__ == "__main__":
    raise SystemExit(main())
