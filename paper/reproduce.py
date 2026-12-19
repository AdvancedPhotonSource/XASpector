#!/usr/bin/env python3
"""Rebuild every number, table and figure of the paper from the released source data, then compare with the paper.

    pixi run fetch-omnixas      # once: the OmniXAS XANES targets, into data/omnixas
    pixi run paper              # this script; XASPECTOR_DATA (default ./data) holds source_data/ and omnixas/

Steps, each a script that can also be run alone from the repository root:
    paper/claims.py            every quantitative statement      -> paper/build/numbers.json
    paper/tables.py             the supplementary tables          -> paper/build/tables/*.tex
    paper/figures/make_all.py   the main and supplementary figures -> paper/build/figures/*.pdf
    paper/check.py              rebuilt values against the paper  -> paper/build/differences.md

It also writes paper/build/inputs_read.txt: every file under XASPECTOR_DATA that the steps opened.
"""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
STEPS = ("paper/claims.py", "paper/tables.py", "paper/figures/make_all.py", "paper/check.py")
DATA = Path(os.environ.get("XASPECTOR_DATA", ROOT / "data")).resolve()
BUILD = Path(os.environ.get("XASPECTOR_BUILD", ROOT / "paper" / "build"))

# Loaded by every step's interpreter (sitecustomize): appends each opened file under a folder of DATA to a log, as
# <folder>/<path inside it>. Folders are matched by their real path, so DATA's folders may be links elsewhere.
HOOK = """import os, sys
_log = os.environ["XASPECTOR_TRACE_LOG"]
_roots = [r.split("=", 1) for r in os.environ["XASPECTOR_TRACE_ROOTS"].split(os.pathsep)]
def _hook(event, args):
    if event == "open" and isinstance(args[0], (str, os.PathLike)):
        p = os.path.realpath(os.fspath(args[0]))
        for name, root in _roots:
            if p.startswith(root + os.sep):
                with _real_open(_log, "a") as f:
                    f.write(name + p[len(root):] + "\\n")
                break
import io
_real_open = io.open
sys.addaudithook(_hook)
"""


def main():
    failed = []
    BUILD.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as hook_dir:
        (Path(hook_dir) / "sitecustomize.py").write_text(HOOK)
        log = Path(hook_dir) / "reads.log"
        roots = os.pathsep.join(f"{c.name}={c.resolve()}" for c in sorted(DATA.iterdir()) if c.is_dir())
        env = {**os.environ, "XASPECTOR_TRACE_ROOTS": roots, "XASPECTOR_TRACE_LOG": str(log),
               "PYTHONPATH": os.pathsep.join(filter(None, [hook_dir, os.environ.get("PYTHONPATH")]))}
        for step in STEPS:
            start = time.time()
            code = subprocess.run([sys.executable, str(ROOT / step)], cwd=ROOT, env=env).returncode
            print(f"{step}: {'ok' if code == 0 else f'failed ({code})'} in {time.time() - start:.0f} s", flush=True)
            if code:
                failed.append(step)
        reads = sorted(set(log.read_text().splitlines()) if log.exists() else set())
    (BUILD / "inputs_read.txt").write_text("".join(f"{p}\n" for p in reads))
    print(f"{len(reads)} data files read; list in {BUILD / 'inputs_read.txt'}", flush=True)
    if failed:
        sys.exit(f"failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
