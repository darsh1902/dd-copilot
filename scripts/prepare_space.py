"""Assemble the files of the Hugging Face Space (Docker SDK) in one folder, ready to upload.

The Space is its own git repo, and data/ is gitignored here, so the filings reach it through
this bundle: the code the image needs, Dockerfile.space as `Dockerfile` (the name Spaces
builds), its ignore file as `.dockerignore`, README.md with the Space's settings header, and
the PDFs from data/corpus/. See docs/DEPLOY.md.

    python scripts/prepare_space.py                      # -> build/space
    python scripts/prepare_space.py --out ../my-space    # e.g. a clone of the Space repo
    hf upload <user>/<space> build/space . --repo-type space

Only the paths it writes are replaced in the output folder; anything else there (such as a
.git folder) is left alone.
"""

import argparse
import shutil
import sys
from pathlib import Path

import structlog

log = structlog.get_logger("prepare_space")

ROOT = Path(__file__).resolve().parent.parent

# Copied as they are. docs/ and the evals write-ups are not in the image; they are there so the
# README's links work on the Space page.
TREES = ("core", "adapters", "api", "ui", "prompts", "scripts", ".streamlit", "docs")
FILES = ("pyproject.toml", "evals/README.md", "evals/results.md")
RENAMED = {"Dockerfile.space": "Dockerfile", "Dockerfile.space.dockerignore": ".dockerignore"}

# Spaces reads the Space's settings from the README's YAML header.
SPACE_HEADER = """\
---
title: Due Diligence Co-Pilot
emoji: 📑
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: Cited due-diligence answers over SEC 10-K filings
---

"""

# The Hub stores binary files with Xet/LFS; `hf upload` does that by itself, and this line
# makes a plain `git push` do it too.
GITATTRIBUTES = "*.pdf filter=lfs diff=lfs merge=lfs -text\n"

_IGNORE = shutil.ignore_patterns("__pycache__", "*.py[cod]", ".DS_Store")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "space", help="output folder")
    parser.add_argument(
        "--corpus", type=Path, default=ROOT / "data" / "corpus", help="filing PDFs to bundle"
    )
    return parser.parse_args(argv)


def replace_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=_IGNORE)


def copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def bundle(out: Path, corpus: Path) -> list[Path]:
    """Write the Space's files to `out`; return the bundled PDFs."""
    if out.resolve() == ROOT:
        raise ValueError("--out must not be the project folder")
    out.mkdir(parents=True, exist_ok=True)
    for name in TREES:
        replace_tree(ROOT / name, out / name)
    for name in FILES:
        copy_file(ROOT / name, out / name)
    for src, dst in RENAMED.items():
        copy_file(ROOT / src, out / dst)
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    (out / "README.md").write_text(SPACE_HEADER + readme, encoding="utf-8")
    (out / ".gitattributes").write_text(GITATTRIBUTES, encoding="utf-8")

    pdfs = sorted(corpus.glob("*.pdf"))
    target = out / "data" / "corpus"
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    for pdf in pdfs:
        shutil.copy2(pdf, target / pdf.name)
    return pdfs


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        pdfs = bundle(args.out, args.corpus)
    except (OSError, ValueError) as exc:
        log.error("prepare_space_failed", error=str(exc))
        return 1
    if not pdfs:
        # Still a working Space: it starts with an empty index and visitors upload filings.
        log.warning("no_filings_bundled", corpus=str(args.corpus))
    log.info(
        "space_ready",
        out=str(args.out),
        filings=[p.name for p in pdfs],
        mb=round(sum(p.stat().st_size for p in pdfs) / 2**20, 1),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
