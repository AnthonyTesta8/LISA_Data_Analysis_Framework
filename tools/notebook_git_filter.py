"""Keep notebook outputs local while Git stores notebook source.

Install once per Git clone with this project's Python environment:
    python tools/notebook_git_filter.py --install

Git calls this script without arguments to clean notebook content on stdin.
The working notebook, generated files and reference plots are not modified.
"""

import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys


def install():
    root = Path(__file__).resolve().parents[1]
    actual = subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel"], cwd=root, text=True,
    ).strip()
    if Path(actual).resolve() != root:
        raise SystemExit("Run this installer from a Git clone of Framework Project.")
    command = shlex.join([
        Path(sys.executable).resolve().as_posix(),
        Path(__file__).resolve().as_posix(),
    ])
    subprocess.run(["git", "config", "--local", "filter.notebook-source.clean", command], cwd=root, check=True)
    subprocess.run(["git", "config", "--local", "filter.notebook-source.smudge", command + " --smudge"], cwd=root, check=True)
    subprocess.run(["git", "config", "--local", "filter.notebook-source.required", "true"], cwd=root, check=True)
    print("Notebook source filter installed. Outputs stay in your working notebooks.")


def clean():
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    notebook = json.load(sys.stdin)
    for cell in notebook.get("cells", []):
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
            cell.get("metadata", {}).pop("execution", None)
    notebook.get("metadata", {}).pop("widgets", None)
    json.dump(notebook, sys.stdout, ensure_ascii=False, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    if sys.argv[1:] == ["--install"]:
        install()
    elif sys.argv[1:] == ["--smudge"]:
        shutil.copyfileobj(sys.stdin.buffer, sys.stdout.buffer)
    elif sys.argv[1:]:
        raise SystemExit("Usage: python tools/notebook_git_filter.py [--install | --smudge]")
    else:
        clean()
