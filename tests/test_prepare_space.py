"""The Hugging Face Space bundle (scripts/prepare_space.py), written to a temporary folder."""

from pathlib import Path

import pytest

from scripts.prepare_space import ROOT, bundle


def test_bundle_has_what_the_space_builds_from(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "ZETA_2026_10K.pdf").write_bytes(b"%PDF-1.7 invented")
    out = tmp_path / "space"
    (out / ".git").mkdir(parents=True)  # e.g. a clone of the Space repo: kept
    (out / "core").mkdir()
    (out / "core" / "stale.py").write_text("")  # replaced with the current tree

    assert bundle(out, corpus) == [corpus / "ZETA_2026_10K.pdf"]

    assert (out / "Dockerfile").read_text() == (ROOT / "Dockerfile.space").read_text()
    assert "!data/corpus" in (out / ".dockerignore").read_text()
    readme = (out / "README.md").read_text()
    assert readme.startswith("---\n") and "sdk: docker\napp_port: 7860\n" in readme
    assert (out / "data" / "corpus" / "ZETA_2026_10K.pdf").exists()
    assert (out / "scripts" / "start_space.sh").exists()
    assert (out / "core" / "container.py").exists()
    assert not (out / "core" / "stale.py").exists()
    assert (out / ".git").is_dir()
    assert not list(out.rglob("__pycache__"))
    assert not (out / ".env").exists() and not (out / "tests").exists()


def test_bundle_refuses_the_project_folder(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="project folder"):
        bundle(ROOT, tmp_path)
