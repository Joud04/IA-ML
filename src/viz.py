"""Style graphique commun (notebook, slides) : palette validée et sauvegarde des figures."""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from src.config import CITIES, FIGURES_DIR

# Palette catégorielle validée (daltonisme : ΔE CVD ≥ 12,6) — ordre fixe, une couleur par ville
CITY_COLORS: dict[str, str] = {
    "bordeaux": "#257de0",
    "lyon": "#f47230",
    "paris": "#00b894",
    "pays-basque": "#6a4ce2",
}
CITY_COLORS_LABEL: dict[str, str] = {CITIES[k]: v for k, v in CITY_COLORS.items()}
NEUTRAL = "#8a8a8a"
TEXT = "#191919"
TEXT_2 = "#666666"
ACCENT = "#257de0"

# Rampe séquentielle mono-teinte (clair → foncé) pour les magnitudes (prix)
PRICE_CMAP = LinearSegmentedColormap.from_list("price_blues", ["#cfe3fa", "#257de0", "#0b2f5c"])


def setup_style() -> None:
    """Style matplotlib sobre : grille discrète, axes légers, police lisible."""
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 170, "savefig.bbox": "tight",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": "#d0d0d0", "axes.linewidth": 0.8,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": "#ececec", "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 10, "axes.labelcolor": TEXT_2,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.frameon": False, "legend.fontsize": 9,
        "lines.linewidth": 2, "font.family": "DejaVu Sans", "text.color": TEXT,
    })


def savefig(fig: plt.Figure, name: str) -> str:
    """Enregistre la figure dans docs/figures/{name}.png et renvoie le chemin."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path)
    return str(path)
