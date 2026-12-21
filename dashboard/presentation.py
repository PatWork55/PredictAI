"""Utilitaires de présentation du démonstrateur PredictAI."""

from base64 import b64encode
from pathlib import Path

import altair as alt
from PIL import Image, UnidentifiedImageError


DEMO_VERSION = "1.2.0"


def find_image(directory: Path, *names: str) -> Path | None:
    """Sélectionne la première image locale lisible."""
    for name in names:
        path = directory / name
        try:
            if path.suffix.casefold() == ".svg":
                if "<svg" in path.read_text(encoding="utf-8"):
                    return path
            else:
                with Image.open(path) as image:
                    image.load()
                return path
        except (OSError, ValueError, UnidentifiedImageError):
            continue
    return None


def hero_background(image: Path | None) -> str:
    """Construit la couche photo sans rendre le fond sombre dépendant d’elle."""
    if image is None:
        return ""
    try:
        payload = b64encode(image.read_bytes()).decode("ascii")
    except OSError:
        return ""
    image_type = "webp" if image.suffix.casefold() == ".webp" else "jpeg"
    return f':root {{ --pa-hero-photo: url("data:image/{image_type};base64,{payload}"); }}'


def inference_chart(metrics):
    """Cadre les neuf configurations et superpose le point du MLP."""
    times = metrics["batch_inference_ms"]
    errors = metrics["rmse"]
    x_domain = [float(times.min() / 1.35), float(times.max() * 1.35)]
    padding = max(float(errors.max() - errors.min()) * 0.12, 1)
    y_domain = [max(0, float(errors.min() - padding)), float(errors.max() + padding)]
    base = alt.Chart(metrics).encode(
        x=alt.X(
            "batch_inference_ms:Q",
            title="Inférence de 100 fenêtres (ms, échelle logarithmique)",
            scale=alt.Scale(type="log", domain=x_domain, nice=False),
            axis=alt.Axis(format="~g", tickCount=6, grid=True),
        ),
        y=alt.Y(
            "rmse:Q",
            title="RMSE (cycles)",
            scale=alt.Scale(domain=y_domain, zero=False, nice=False),
        ),
        tooltip=[
            alt.Tooltip("Modèle:N", title="Configuration"),
            alt.Tooltip("rmse:Q", title="RMSE (cycles)", format=".2f"),
            alt.Tooltip(
                "batch_inference_ms:Q", title="Inférence de 100 fenêtres (ms)", format=".3f"
            ),
            alt.Tooltip("mae:Q", title="MAE (cycles)", format=".2f"),
        ],
    )
    others = base.transform_filter(alt.datum.model != "mlp").mark_circle(
        size=105,
        color="#395B72",
        opacity=0.95,
        stroke="white",
        strokeWidth=1,
    )
    mlp = base.transform_filter(alt.datum.model == "mlp").mark_point(
        shape="diamond",
        size=230,
        filled=True,
        color="#007C72",
        stroke="#0B1729",
        strokeWidth=1.5,
    )
    label = mlp.mark_text(align="left", dx=11, dy=-9, fontWeight="bold", color="#075C55").encode(
        text=alt.value("MLP")
    )
    return (others + mlp + label).properties(height=280)


SENSOR_FAMILIES = {
    "Températures": ("T2", "T24", "T30", "T50"),
    "Pressions": ("P2", "P15", "P30", "Ps30"),
    "Vitesses de rotation": ("Nf", "Nc", "NRf", "NRc", "Nf_dmd", "PCNfR_dmd"),
    "Débits": ("W31", "W32"),
    "Autres paramètres de fonctionnement": ("epr", "phi", "BPR", "farB", "htBleed"),
}

FAMILY_IMAGES = {
    "Températures": ("temperature_sensor.webp", "thermocouple.jpg"),
    "Pressions": ("pressure_sensor.webp",),
    "Vitesses de rotation": ("fan.webp",),
    "Débits": ("turbine.webp", "turbine-blade.svg"),
    "Autres paramètres de fonctionnement": ("compressor.webp", "compressor.jpg"),
}


def sensor_family(symbol):
    """Groupe les types de mesure à partir des symboles NASA documentés."""
    return next(
        (name for name, symbols in SENSOR_FAMILIES.items() if symbol in symbols),
        "Autres paramètres de fonctionnement",
    )


def sparkline(values):
    """Trace une courbe miniature à échelle locale à partir des valeurs fournies."""
    values = list(map(float, values))
    low, high = min(values), max(values)
    span = high - low
    points = " ".join(
        f"{2 + 96 * index / max(len(values) - 1, 1):.2f},"
        f"{(19 - 16 * (value - low) / span if span else 11):.2f}"
        for index, value in enumerate(values)
    )
    return (
        '<svg class="pa-spark" viewBox="0 0 100 22" preserveAspectRatio="none" aria-hidden="true">'
        f'<polyline points="{points}" fill="none" vector-effect="non-scaling-stroke"/></svg>'
    )
