"""Contrôle les ressources locales facultatives et les bornes du graphique."""

from pathlib import Path

import pandas as pd
from PIL import Image

from dashboard.presentation import find_image, hero_background, inference_chart


ROOT = Path(__file__).resolve().parents[1]


def test_hero_uses_local_image_and_keeps_css_fallback(tmp_path):
    (tmp_path / "engine_hero.webp").write_bytes(b"fichier illisible")
    assert find_image(tmp_path, "engine_hero.webp", "cmapss-engine.jpg") is None
    assert hero_background(None) == ""

    Image.new("RGB", (30, 20)).save(tmp_path / "cmapss-engine.jpg")
    fallback = find_image(tmp_path, "engine_hero.webp", "cmapss-engine.jpg")
    assert fallback.name == "cmapss-engine.jpg"
    assert "data:image/jpeg;base64," in hero_background(fallback)
    Image.new("RGB", (30, 20)).save(tmp_path / "engine_hero.webp")
    preferred = find_image(tmp_path, "engine_hero.webp", "cmapss-engine.jpg")
    assert preferred.name == "engine_hero.webp"
    assert "data:image/webp;base64," in hero_background(preferred)


def test_scatter_covers_nine_points_and_labels_the_mlp():
    path = ROOT / "artifacts" / "fd001_final_evaluation" / "metrics.csv"
    metrics = pd.read_csv(path).assign(Modèle=lambda table: table["model"])
    spec = inference_chart(metrics).to_dict()
    assert len(next(iter(spec["datasets"].values()))) == 9
    for layer in spec["layer"]:
        x_scale = layer["encoding"]["x"]["scale"]
        y_scale = layer["encoding"]["y"]["scale"]
        assert 0 < x_scale["domain"][0] < metrics.batch_inference_ms.min()
        assert x_scale["domain"][1] > metrics.batch_inference_ms.max()
        assert y_scale["domain"][0] < metrics.rmse.min()
        assert y_scale["domain"][1] > metrics.rmse.max()
    assert spec["layer"][1]["mark"]["shape"] == "diamond"
    assert spec["layer"][2]["encoding"]["text"]["value"] == "MLP"
