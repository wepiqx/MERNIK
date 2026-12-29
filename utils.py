import os


def parse_quant_size(output: str) -> float | None:
    """Extract quant size from full output (prefers quant over model size)."""
    import re
    m = re.search(r"quant size\s*=\s*([0-9.]+)\s*MiB", output)
    if m:
        return float(m.group(1))
    m = re.search(r"model size\s*=\s*([0-9.]+)\s*MiB", output)
    if m:
        return float(m.group(1))
    return None


def find_llama_cpp_binary(root: str | os.PathLike, name: str) -> str | None:
    from pathlib import Path

    root_path = Path(root).expanduser()
    exe_names = [name, name + ".exe"]
    if root_path.is_file():
        if root_path.name in exe_names:
            return str(root_path.resolve())
        return None
    if not root_path.is_dir():
        return None

    build_bin = root_path / "build" / "bin"
    bases = [
        root_path,
        root_path / "bin",
        root_path / "build",
        build_bin,
        build_bin / "Release",
        build_bin / "Debug",
        root_path / "bin" / "Release",
        root_path / "bin" / "Debug",
        root_path / "Release",
        root_path / "Debug",
    ]
    for base in bases:
        for exe in exe_names:
            candidate = base / exe
            if candidate.is_file():
                return str(candidate.resolve())
    # Non-standard build dirs (build-cuda, build-release, ...): scan
    # build-*/bin then build-*/ after the standard locations above,
    # so a plain `build` always wins when several builds coexist.
    for build_dir in sorted(root_path.glob("build-*")):
        if not build_dir.is_dir():
            continue
        for base in (build_dir / "bin", build_dir):
            for exe in exe_names:
                candidate = base / exe
                if candidate.is_file():
                    return str(candidate.resolve())
    return None
