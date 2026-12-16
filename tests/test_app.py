"""Test de fumée de la Web App Streamlit (démarrage + interactions)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import HISTORY_PATH, METRICS_PATH, PIPELINE_PATH, TRAIN_VIEW_PATH  # noqa: E402

pytestmark = pytest.mark.skipif(
    not all(p.exists() for p in (HISTORY_PATH, TRAIN_VIEW_PATH, METRICS_PATH, PIPELINE_PATH)),
    reason="artefacts absents (lancer la collecte puis src/train.py --rebuild)")

APP = str(ROOT / "app" / "streamlit_app.py")


def _run():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    return at


def test_app_starts_without_exception():
    at = _run()
    assert not at.exception, at.exception
    assert len(at.tabs) == 4
    assert "€" in at.markdown[2].value or any("Prix conseillé" in m.value for m in at.markdown)


@pytest.mark.parametrize("city", ["bordeaux", "paris", "pays-basque"])
def test_simulator_city_change(city):
    at = _run()
    at.selectbox[0].set_value(city).run()
    assert not at.exception, at.exception


def test_simulator_inputs_change():
    at = _run()
    at.number_input[0].set_value(8).run()   # voyageurs
    at.toggle[0].set_value(True).run()      # superhost
    assert not at.exception, at.exception
