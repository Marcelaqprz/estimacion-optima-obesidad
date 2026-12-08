"""Estilo común de las gráficas (plotly) del notebook."""

import plotly.graph_objects as go
import plotly.io as pio

# Primeros colores categóricos de una paleta validada para daltonismo.
AZUL, NARANJA, AQUA, MORADO = "#257de0", "#f47230", "#00b894", "#8e5cd9"
SERIES = [AZUL, NARANJA, AQUA, MORADO]
TEXTO, TEXTO_2, REJILLA = "#191919", "#666666", "#e6e6e6"
AZULES = [[0, "#eaf2fc"], [1, "#0b4c96"]]                         # secuencial (magnitud)
DIVERGENTE = [[0, AZUL], [0.5, "#f2f2f2"], [1, NARANJA]]           # divergente (signo)


def aplicar_estilo(renderer: str = "plotly_mimetype"):
    """Registra la plantilla ``eo`` y la deja como predeterminada.

    ``plotly_mimetype`` guarda cada figura como JSON interactivo, que JupyterLab
    (extensión incluida en el paquete plotly) y VS Code muestran directamente.
    """
    plantilla = go.layout.Template(pio.templates["simple_white"])
    plantilla.layout.update(
        colorway=SERIES,
        font=dict(family="Arial, sans-serif", size=13, color=TEXTO),
        title=dict(x=0.0, xanchor="left", font=dict(size=16, color=TEXTO)),
        margin=dict(l=70, r=30, t=70, b=60),
        hoverlabel=dict(bgcolor="white", font_size=12),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    for eje in ("xaxis", "yaxis"):
        plantilla.layout[eje].update(showgrid=True, gridcolor=REJILLA, linecolor=REJILLA,
                                     tickcolor=REJILLA, title_font=dict(color=TEXTO_2),
                                     tickfont=dict(color=TEXTO_2), zeroline=False)
    pio.templates["eo"] = plantilla
    pio.templates.default = "eo"
    pio.renderers.default = renderer
