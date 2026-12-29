#!/usr/bin/env python3
"""Dependency-free environment doctor (stdlib only).

Works on a bare Python install before `pip install -r requirements.txt`:
checks the interpreter version, importability of MERNIK's packages,
and llama.cpp binary discovery. Mirrors `main.py --doctor` (which
needs the packages installed to import at all).

    python scripts/doctor.py [--llama.cpp PATH]

Exit 0 = ready, 1 = required items missing (hints printed).
"""
import importlib
import os
import shutil
import sys


def main():
    argv = sys.argv[1:]
    llama_cpp = None
    if "--llama.cpp" in argv:
        i = argv.index("--llama.cpp")
        if i + 1 < len(argv):
            llama_cpp = argv[i + 1]
    failures = []

    def row(name, good, detail="", fatal=True):
        tag = "OK  " if good else ("MISS" if fatal else "warn")
        print(f"  [{tag}] {name} {detail}")
        if fatal and not good:
            failures.append(name)

    print("MERNIK doctor (scripts/doctor.py, stdlib-only)")
    v = sys.version_info
    row(f"Python {v.major}.{v.minor}.{v.micro}", v >= (3, 10),
        "(need >= 3.10; tested on 3.12-3.14)")
    for mod, label, fatal in (
            ("numpy", "numpy", True), ("gguf", "gguf", True),
            ("safetensors", "safetensors", True),
            ("ml_dtypes", "ml_dtypes", True),
            ("huggingface_hub", "huggingface_hub (HF uploads)", False),
            ("requests", "requests", False),
            ("evalplus", "evalplus (HumanEval verify only)", False)):
        try:
            m = importlib.import_module(mod)
            row(label, True, getattr(m, "__version__", ""))
        except Exception as e:
            row(label, False, f"({e})", fatal=fatal)
            if fatal:
                print("       -> pip install -r requirements.txt")

    def resolve(binname, envvar):
        if llama_cpp:
            root = os.path.abspath(os.path.expanduser(llama_cpp))
            for cand in (os.path.join(root, "build/bin", binname),
                         os.path.join(root, "build", binname),
                         os.path.join(root, binname),
                         root if os.path.basename(root) == binname
                         else ""):
                if cand and os.path.isfile(cand):
                    return cand
        if os.environ.get(envvar):
            return os.environ[envvar]
        return shutil.which(binname)

    q = resolve("llama-quantize", "LLAMA_QUANTIZE")
    row("llama-quantize", q is not None,
        f"({q})" if q else "(build llama.cpp, pass --llama.cpp, "
        "set LLAMA_QUANTIZE, or put build/bin on PATH)")
    for b, e in (("llama-perplexity", "LLAMA_PPL"),
                 ("llama-server", "LLAMA_SERVER")):
        p = resolve(b, e)
        row(f"{b} (eval/verify)", p is not None,
            f"({p})" if p else "(optional)", fatal=False)
    dr = os.environ.get("MERNIK_DATA_ROOT")
    print(f"  [info] MERNIK_DATA_ROOT = {dr or 'unset'} "
          "(only pool/label tooling needs it)")
    if failures:
        print(f"DOCTOR FAIL: {len(failures)} required item(s) missing: "
              f"{', '.join(failures)}")
        return 1
    print("DOCTOR PASS: environment ready (see the quick start in README.md)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
