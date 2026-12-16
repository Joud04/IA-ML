"""Collecte automatisée des fichiers `listings.csv.gz` Inside Airbnb.

Villes : Bordeaux, Lyon, Paris, Pays Basque — tous les snapshots publiés.

Sources de découverte des URLs :
1. le DOM HTML de https://insideairbnb.com/get-the-data/ (snapshot courant de chaque ville) ;
2. les données Gatsby (`page-data` + static queries) qui alimentent les tableaux d'archives
   dépliables (« show archived data ») : chaque publication y figure avec `dataRoot` + `publishDate`.

Usage : python src/data/collect_insideairbnb.py [--force] [--cities lyon paris]
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import logging
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, unquote, urljoin

import requests
from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import CITIES, INVENTORY_PATH, MANIFEST_PATH, RAW_DIR  # noqa: E402

BASE_URL = "https://insideairbnb.com"
GET_DATA_URL = f"{BASE_URL}/get-the-data/"
PAGE_DATA_URL = f"{BASE_URL}/page-data/get-the-data/page-data.json"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "fr-FR,fr;q=0.9,en;q=0.8",
}
URL_RE = re.compile(
    r"https?://data\.insideairbnb\.com/[^\s\"'<>]*?/(?P<city>[a-z-]+)/"
    r"(?P<date>\d{4}-\d{2}-\d{2})/data/listings\.csv\.gz"
)

log = logging.getLogger("collect")


def make_session(retries: int = 4) -> requests.Session:
    """Session HTTP avec retries exponentiels sur erreurs réseau / 5xx / 429."""
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    session = requests.Session()
    session.headers.update(HEADERS)
    retry = Retry(total=retries, backoff_factor=1.5,
                  status_forcelist=(429, 500, 502, 503, 504), allowed_methods=("GET", "HEAD"))
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def normalise_url(url: str) -> str:
    """Encode les caractères non ASCII (ex. `pyrénées`) d'une URL de fichier."""
    return quote(unquote(url), safe=":/")


def urls_from_html(html: str) -> set[str]:
    """Extrait toutes les URLs `listings.csv.gz` du DOM (tableaux visibles et masqués)."""
    soup = BeautifulSoup(html, "lxml")
    found = {a["href"] for a in soup.find_all("a", href=True)
             if a["href"].endswith("listings.csv.gz")}
    found |= {m.group(0) for m in URL_RE.finditer(html)}  # liens éventuels hors <a>
    return found


def urls_from_gatsby(session: requests.Session, timeout: int = 30) -> set[str]:
    """Reconstruit les URLs d'archives à partir des static queries Gatsby."""
    found: set[str] = set()
    page_data = session.get(PAGE_DATA_URL, timeout=timeout).json()
    for qhash in page_data.get("staticQueryHashes", []):
        resp = session.get(f"{BASE_URL}/page-data/sq/d/{qhash}.json", timeout=timeout)
        if resp.status_code != 200:
            continue
        resp.encoding = "utf-8"
        text = resp.text
        found |= {m.group(0) for m in URL_RE.finditer(text)}
        for obj in _walk_json(resp.json()):
            root, date = obj.get("dataRoot"), obj.get("publishDate")
            if isinstance(root, str) and isinstance(date, str):
                found.add(urljoin(root if root.endswith("/") else root + "/",
                                  f"{date}/data/listings.csv.gz"))
    return found


def _walk_json(node):
    """Parcourt récursivement un JSON et renvoie tous les dictionnaires."""
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from _walk_json(value)
    elif isinstance(node, list):
        for value in node:
            yield from _walk_json(value)


def discover(session: requests.Session, cities: list[str]) -> list[dict]:
    """Retourne la liste triée {city, date, url} des fichiers à collecter."""
    resp = session.get(GET_DATA_URL, timeout=30)
    resp.raise_for_status()
    resp.encoding = "utf-8"  # pas de charset dans l'en-tête → sinon `pyrénées` mal décodé
    urls = urls_from_html(resp.text)
    try:
        urls |= urls_from_gatsby(session)
    except (requests.RequestException, ValueError) as exc:
        log.warning("Archives Gatsby indisponibles (%s) — snapshot courant uniquement", exc)

    targets: dict[tuple[str, str], dict] = {}
    for url in urls:
        m = URL_RE.search(unquote(url))
        if not m or m.group("city") not in cities or "/france/" not in unquote(url):
            continue
        key = (m.group("city"), m.group("date"))
        targets[key] = {"city": key[0], "date": key[1], "url": normalise_url(url)}
    return [targets[k] for k in sorted(targets)]


def is_valid_gzip(path: Path) -> bool:
    """Vrai si le fichier est un gzip complet et lisible."""
    try:
        with gzip.open(path, "rb") as fh:
            while fh.read(1 << 20):
                pass
        return True
    except (OSError, EOFError):
        return False


def download(session: requests.Session, url: str, dest: Path, force: bool = False) -> str:
    """Télécharge `url` vers `dest` (écriture atomique). Retourne le statut."""
    if dest.exists() and not force and is_valid_gzip(dest):
        return "déjà présent"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    with session.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
    if not is_valid_gzip(tmp):
        tmp.unlink(missing_ok=True)
        raise OSError(f"Archive corrompue : {url}")
    tmp.replace(dest)
    return "téléchargé"


def profile_csv(path: Path) -> tuple[int, int]:
    """Nombre de lignes (annonces) et de colonnes d'un listings.csv.gz."""
    import pandas as pd

    df = pd.read_csv(path, compression="gzip", low_memory=False, usecols=None)
    return int(df.shape[0]), int(df.shape[1])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cities", nargs="+", default=list(CITIES), choices=list(CITIES))
    parser.add_argument("--force", action="store_true", help="re-télécharger même si présent")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    session = make_session()
    targets = discover(session, args.cities)
    log.info("%d fichiers listings.csv.gz découverts", len(targets))
    if not targets:
        log.error("Aucune URL trouvée — structure du site modifiée ?")
        return 1

    manifest = []
    for t in targets:
        dest = RAW_DIR / t["city"] / t["date"] / "listings.csv.gz"
        try:
            status = download(session, t["url"], dest, force=args.force)
        except (requests.RequestException, OSError) as exc:
            log.error("ÉCHEC %s %s : %s", t["city"], t["date"], exc)
            continue
        n_rows, n_cols = profile_csv(dest)
        log.info("%-12s %s  %-13s %7d lignes  %d colonnes",
                 t["city"], t["date"], status, n_rows, n_cols)
        manifest.append({**t, "path": dest.relative_to(RAW_DIR.parent.parent).as_posix(),
                         "size_mb": round(dest.stat().st_size / 1e6, 2),
                         "n_rows": n_rows, "n_cols": n_cols})
        time.sleep(0.5)  # politesse envers le serveur

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps({
        "source": GET_DATA_URL,
        "collected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": manifest,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    INVENTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(INVENTORY_PATH, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["ville", "date_snapshot", "url",
                                                "nb_lignes", "nb_colonnes", "taille_mo"])
        writer.writeheader()
        for m in manifest:
            writer.writerow({"ville": CITIES[m["city"]], "date_snapshot": m["date"],
                             "url": m["url"], "nb_lignes": m["n_rows"],
                             "nb_colonnes": m["n_cols"], "taille_mo": m["size_mb"]})

    print("\n=== BILAN DE LA COLLECTE ===")
    total = 0
    for slug, label in CITIES.items():
        rows = [m for m in manifest if m["city"] == slug]
        n = sum(m["n_rows"] for m in rows)
        total += n
        dates = ", ".join(m["date"] for m in rows)
        print(f"{label:<12} {len(rows)} snapshot(s)  {n:>9,} lignes  [{dates}]")
    print(f"{'TOTAL':<12} {len(manifest)} fichiers    {total:>9,} lignes")
    return 0 if len(manifest) == len(targets) else 2


if __name__ == "__main__":
    sys.exit(main())
