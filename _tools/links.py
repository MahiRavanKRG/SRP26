"""Check that the workspace catalog resolves (ICM walk test).

Checks, relative to each file:
  * markdown links ](path) in AGENTS.md, every CONTEXT.md and _shared/*.md
  * backticked paths in the "## Inputs" section of every CONTEXT.md
  * the "@file" pointer in CLAUDE.md
Skips http(s) links, anchors and paths containing <placeholders> or wildcards.

    uv run --no-sync python -I _tools/links.py          # catalog files only
    uv run --no-sync python -I _tools/links.py --all    # also every other tracked-looking .md (excluding _archive, results)
Exit code 1 if anything is broken.
"""
import re
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", "node_modules", "_archive", "results", "envs", ".claude"}
LINK = re.compile(r"\]\(([^)\s]+)\)")
TICK = re.compile(r"`([^`\s]+)`")


def catalog_files(all_md: bool):
    files = [ROOT / "AGENTS.md"] + sorted((ROOT / "_shared").glob("*.md"))
    for p in sorted(ROOT.rglob("*.md")):
        if any(part in SKIP_DIRS for part in p.relative_to(ROOT).parts[:-1]):
            continue
        if p.name == "CONTEXT.md" or (all_md and p not in files):
            files.append(p)
    return files


def skip(target: str) -> bool:
    return (target.startswith(("http://", "https://", "mailto:", "#")) or any(c in target for c in "<>*{}|$")
            or target.startswith("-"))


def resolve(base: Path, target: str, allow_root: bool = False) -> bool:
    target = unquote(target.split("#")[0])
    if not target:
        return True
    return (base.parent / target).exists() or (allow_root and (ROOT / target).exists())


def inputs_section(text: str) -> str:
    m = re.search(r"^## Inputs\n(.*?)(?=^## |\Z)", text, flags=re.M | re.S)
    body = m.group(1) if m else ""
    # "Do NOT load:" lines name things to avoid, not inputs
    return "\n".join(line for line in body.splitlines() if not line.startswith("Do NOT load"))


def main() -> int:
    broken = []
    for f in catalog_files("--all" in sys.argv):
        text = f.read_text(encoding="utf-8", errors="replace")
        rel = f.relative_to(ROOT)
        for t in LINK.findall(text):
            if not skip(t) and not resolve(f, t):
                broken.append(f"{rel}: link -> {t}")
        if f.name == "CONTEXT.md":
            for t in TICK.findall(inputs_section(text)):
                if "/" in t and not skip(t) and not resolve(f, t, allow_root=True):
                    broken.append(f"{rel}: input -> {t}")
    claude = ROOT / "CLAUDE.md"
    if claude.exists():
        for t in re.findall(r"^@(\S+)", claude.read_text(encoding="utf-8"), flags=re.M):
            if not resolve(claude, t):
                broken.append(f"CLAUDE.md: pointer -> {t}")
    for b in broken:
        print("BROKEN", b)
    print("pass" if not broken else f"fail: {len(broken)} broken")
    return 1 if broken else 0


if __name__ == "__main__":
    sys.exit(main())
