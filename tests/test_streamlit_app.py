"""Tests d'interface de la Web App (streamlit.testing.v1.AppTest)."""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import METRICS_PATH, PIPELINE_PATH  # noqa: E402
from src.webapp_artifacts import WEBAPP_DIR  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (PIPELINE_PATH.exists() and METRICS_PATH.exists()
         and (WEBAPP_DIR / "annonces_observatoire.parquet").exists()),
    reason="artefacts absents : lancer `python src/train.py --rebuild`")

APP = str(ROOT / "app" / "streamlit_app.py")
SCENARIOS = {
    "Cas du cours — Cœur Vieux Lyon": "lyon",
    "Paris — Studio Marais": "paris",
    "Bordeaux — Échoppe Chartrons": "bordeaux",
    "Pays Basque — Villa Biarritz Côte des Basques": "pays-basque",
}


@pytest.fixture()
def app():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _price(at) -> float:
    card = next(m.value for m in at.markdown if 'class="big"' in m.value)
    raw = re.search(r'class="big">([^<]+)', card).group(1)
    return float(raw.replace(" ", "").replace("€", "").replace(",", ".").strip())


def _open(at, index: int):
    at.session_state["onglet"] = at.tabs[index].label
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_five_tabs_and_banner(app):
    assert len(app.tabs) == 5
    assert any("Argus IA AirBnB" in m.value and "Joud Atallah" in m.value
               and "Walid Hdilou" in m.value for m in app.markdown)


def test_default_scenario_is_vieux_lyon(app):
    assert app.session_state["f_city"] == "lyon"
    assert app.session_state["f_hood"] == "5e Arrondissement"
    assert 120 <= _price(app) <= 250


@pytest.mark.parametrize("index, marker", [
    (1, "Indicateurs"), (2, "Note méthodologique"), (3, "Prix réel vs prix prédit"),
    (4, "Pipeline de bout en bout")])
def test_each_tab_renders(app, index, marker):
    _open(app, index)
    texts = [m.value for m in app.markdown] + [e.label for e in app.expander]
    assert any(marker in t for t in texts), marker


def test_only_open_tab_is_computed(app):
    """Exécution paresseuse : le simulateur n'est pas recalculé sur un autre onglet."""
    _open(app, 4)
    assert not any('class="big"' in m.value for m in app.markdown)


@pytest.mark.parametrize("scenario, city", SCENARIOS.items())
def test_scenarios_one_click(app, scenario, city):
    app.radio(key="scenario").set_value(scenario).run()
    assert not app.exception, [e.value for e in app.exception]
    assert app.session_state["f_city"] == city
    assert 30 <= _price(app) <= 1500
    assert app.dataframe, "tableau des comparables attendu"


def test_scenario_reset_button(app):
    app.number_input(key="f_acc").set_value(9).run()
    app.button(key="reset_scenario").click().run()
    assert app.session_state["f_acc"] == 4


def test_form_values_survive_tab_switch(app):
    app.number_input(key="f_acc").set_value(5).run()
    _open(app, 1)
    _open(app, 0)
    assert app.session_state["f_acc"] == 5


def test_city_change_updates_neighbourhood(app):
    app.selectbox(key="f_city").set_value("pays-basque").run()
    assert not app.exception
    assert app.session_state["f_hood"] != "5e Arrondissement"


@pytest.mark.parametrize("tab", [1, 2, 3])
def test_filters_restrictive_without_crash(app, tab):
    app.multiselect(key="flt_rooms").set_value(["Shared room"])
    app.slider(key="flt_price").set_value((900, 1000))
    app.radio(key="flt_superhost").set_value("Superhosts")
    _open(app, tab)


@pytest.mark.parametrize("tab", [1, 2, 3])
def test_empty_city_selection_warns(app, tab):
    app.multiselect(key="flt_cities").set_value([])
    _open(app, tab)
    assert any("au moins une ville" in w.value for w in app.warning)


def test_quarter_filter(app):
    app.selectbox(key="flt_quarter").set_value("2026Q1")
    _open(app, 1)
    assert any("mars 2026" in m.value for m in app.markdown)


def test_cached_rerun_is_fast(app):
    t0 = time.perf_counter()
    app.run()
    assert time.perf_counter() - t0 < 2.0
