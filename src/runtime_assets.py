"""Artefacts d'exécution de la Web App et de l'API (déploiement cloud sans `data/raw/`).

Le modèle du simulateur (`models/airbnb_form.joblib`, ≈ 64 Mo) et les six tables Parquet de
l'application (`data/processed/webapp/`, ≈ 5 Mo) ne sont pas versionnés : ils sont regroupés
dans une archive publiée en GitHub Release, téléchargée au premier démarrage si elle manque.

Usage :
    python -m src.runtime_assets --bundle dist/argus_runtime.zip   # construire l'archive
    python -m src.runtime_assets --download                        # récupérer les artefacts
"""
from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import FORM_PATH  # noqa: E402
from src.webapp_artifacts import WEBAPP_DIR  # noqa: E402

log = logging.getLogger("runtime_assets")

URL_ENV = "ARGUS_RUNTIME_URL"
RELEASE_TAG = "runtime-v1"
DEFAULT_URL = (f"https://github.com/Joud04/IA-ML/releases/download/{RELEASE_TAG}/"
               "argus_runtime.zip")
WEBAPP_TABLES: tuple[str, ...] = (
    "annonces_observatoire", "evolution_trimestrielle", "kpis_villes_quartiers",
    "echantillon_carte", "logements_comparables", "predictions_test",
)
TIMEOUT_S = 120


def runtime_files(root: Path = ROOT) -> list[Path]:
    """Fichiers nécessaires à l'exécution (chemins absolus sous `root`)."""
    rel = [FORM_PATH.relative_to(ROOT)]
    rel += [(WEBAPP_DIR / f"{name}.parquet").relative_to(ROOT) for name in WEBAPP_TABLES]
    return [root / r for r in rel]


def missing_files(root: Path = ROOT) -> list[Path]:
    """Artefacts d'exécution absents du disque."""
    return [p for p in runtime_files(root) if not p.exists()]


def runtime_url(secrets: dict | None = None) -> str:
    """URL de l'archive : variable d'environnement, puis secrets Streamlit, puis Release."""
    if os.environ.get(URL_ENV):
        return os.environ[URL_ENV]
    if secrets and secrets.get(URL_ENV):
        return str(secrets[URL_ENV])
    return DEFAULT_URL


def build_bundle(out: Path, root: Path = ROOT) -> Path:
    """Crée l'archive zip des artefacts d'exécution (à publier en Release)."""
    missing = missing_files(root)
    if missing:
        raise FileNotFoundError(f"Artefacts manquants : {[str(m) for m in missing]}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in runtime_files(root):
            zf.write(path, path.relative_to(root).as_posix())
    return out


def extract_bundle(archive: Path, root: Path = ROOT) -> list[Path]:
    """Extrait uniquement les fichiers attendus (aucun chemin arbitraire : pas de zip slip)."""
    expected = {p.relative_to(root).as_posix(): p for p in runtime_files(root)}
    written = []
    with zipfile.ZipFile(archive) as zf:
        names = set(zf.namelist())
        absent = sorted(set(expected) - names)
        if absent:
            raise ValueError(f"Archive incomplète, fichiers absents : {absent}")
        for name, dest in expected.items():
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".part")
            with zf.open(name) as src, open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst)
            tmp.replace(dest)
            written.append(dest)
    return written


def download_runtime(url: str | None = None, root: Path = ROOT) -> list[Path]:
    """Télécharge l'archive et installe les artefacts manquants. Renvoie les fichiers écrits."""
    url = url or runtime_url()
    if not url.startswith(("https://", "http://127.0.0.1", "http://localhost")):
        raise ValueError("URL d'artefacts refusée : HTTPS requis.")
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "argus_runtime.zip"
        req = urllib.request.Request(url, headers={"User-Agent": "argus-airbnb-runtime/1.0"})
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp, open(archive, "wb") as fh:
            shutil.copyfileobj(resp, fh)
        if not zipfile.is_zipfile(archive):
            raise ValueError("Le fichier téléchargé n'est pas une archive zip.")
        return extract_bundle(archive, root)


def ensure_runtime(secrets: dict | None = None, root: Path = ROOT) -> bool:
    """Garantit la présence des artefacts ; télécharge l'archive si besoin. True si complets."""
    if not missing_files(root):
        return True
    written = download_runtime(runtime_url(secrets), root)
    log.info("Artefacts installés : %d fichiers", len(written))
    return not missing_files(root)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Artefacts d'exécution de la Web App")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--bundle", type=Path, help="chemin de l'archive zip à créer")
    group.add_argument("--download", action="store_true", help="télécharger les artefacts")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.bundle:
        out = build_bundle(args.bundle)
        print(f"Archive créée : {out} ({out.stat().st_size / 1e6:.1f} Mo)")
    else:
        ok = ensure_runtime()
        print("Artefacts complets" if ok else "Artefacts incomplets")
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
