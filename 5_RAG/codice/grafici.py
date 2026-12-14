"""Stile comune per le figure della relazione (matplotlib, immagini statiche)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import config  # noqa: E402

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e5e5e5"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # ordine categoriale fisso

plt.rcParams.update({
    "figure.dpi": 150, "savefig.bbox": "tight", "font.size": 9,
    "text.color": TEXT, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def barh(series, title, xlabel, path, label_values=True, sort=True):
    """Barre orizzontali a una sola serie (blu), valori annotati in fondo alla barra."""
    series = series.sort_values() if sort else series[::-1]
    fig, ax = plt.subplots(figsize=(6.4, max(2.2, 0.22 * len(series) + 0.8)))
    ax.barh(series.index.astype(str), series.values, color=SERIES[0], height=0.7)
    ax.grid(axis="y", visible=False)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    if label_values:
        for i, v in enumerate(series.values):
            ax.text(v, i, f" {v:,}".replace(",", "."), va="center", fontsize=7, color=TEXT_2)
    save(fig, path)


def save(fig, name):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / name)
    plt.close(fig)
