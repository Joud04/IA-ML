"""Tests des artefacts d'exécution (archive Release pour le déploiement cloud)."""
import zipfile

import pytest

from src import runtime_assets as RA


def _fake_root(root):
    for path in RA.runtime_files(root):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(path.name.encode())
    return root


def test_bundle_roundtrip(tmp_path):
    src = _fake_root(tmp_path / "src")
    archive = RA.build_bundle(tmp_path / "dist" / "argus_runtime.zip", root=src)
    dest = tmp_path / "clone"
    assert len(RA.missing_files(dest)) == len(RA.runtime_files(dest))
    written = RA.extract_bundle(archive, root=dest)
    assert len(written) == len(RA.runtime_files(dest))
    assert RA.missing_files(dest) == []
    assert (dest / "models" / "airbnb_form.joblib").read_bytes() == b"airbnb_form.joblib"


def test_extract_ignores_unexpected_paths(tmp_path):
    src = _fake_root(tmp_path / "src")
    archive = RA.build_bundle(tmp_path / "a.zip", root=src)
    with zipfile.ZipFile(archive, "a") as zf:
        zf.writestr("../evil.txt", "x")
        zf.writestr(".claude/settings.json", "x")
    dest = tmp_path / "clone"
    RA.extract_bundle(archive, root=dest)
    assert not (tmp_path / "evil.txt").exists()
    assert not (dest / ".claude").exists()


def test_incomplete_archive_is_rejected(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("models/airbnb_form.joblib", "x")
    with pytest.raises(ValueError, match="incomplète"):
        RA.extract_bundle(archive, root=tmp_path / "clone")


def test_url_precedence(monkeypatch):
    monkeypatch.delenv(RA.URL_ENV, raising=False)
    assert RA.runtime_url() == RA.DEFAULT_URL
    assert RA.runtime_url({RA.URL_ENV: "https://exemple.org/a.zip"}) == "https://exemple.org/a.zip"
    monkeypatch.setenv(RA.URL_ENV, "https://env.org/b.zip")
    assert RA.runtime_url({RA.URL_ENV: "https://exemple.org/a.zip"}) == "https://env.org/b.zip"


def test_plain_http_is_refused(tmp_path):
    with pytest.raises(ValueError, match="HTTPS"):
        RA.download_runtime("http://exemple.org/a.zip", root=tmp_path)
