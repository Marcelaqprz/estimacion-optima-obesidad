"""Estilo común de las gráficas del notebook."""

import matplotlib as mpl

# Tres primeros colores categóricos de una paleta validada para daltonismo.
AZUL, NARANJA, AQUA = "#257de0", "#f47230", "#00b894"
SERIES = [AZUL, NARANJA, AQUA]
TEXTO, TEXTO_2, REJILLA = "#191919", "#666666", "#e6e6e6"


def aplicar_estilo():
    mpl.rcParams.update({
        "figure.dpi": 110,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": REJILLA,
        "axes.labelcolor": TEXTO_2,
        "axes.titlecolor": TEXTO,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": mpl.cycler(color=SERIES),
        "grid.color": REJILLA,
        "grid.linewidth": 0.8,
        "xtick.color": TEXTO_2,
        "ytick.color": TEXTO_2,
        "lines.linewidth": 2,
        "lines.markersize": 6,
        "legend.frameon": False,
        "font.size": 10,
    })
