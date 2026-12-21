"""Contrôle les illustrations fournies et les chemins de rendu Streamlit."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from dashboard.presentation import find_image


ROOT = Path(__file__).resolve().parents[1]


def test_supplied_webp_are_decodable():
    images = ROOT / "dashboard/assets/images"
    filenames = (
        "engine_hero.webp",
        "engine_cutaway.webp",
        "temperature_sensor.webp",
        "pressure_sensor.webp",
        "turbine.webp",
        "compressor.webp",
        "fan.webp",
    )
    assert all(find_image(images, name) == images / name for name in filenames)


def test_images_are_rendered_in_the_requested_contexts(monkeypatch):
    st = pytest.importorskip("streamlit")
    from streamlit.elements.image import ImageMixin
    from streamlit.testing.v1 import AppTest

    seen = []
    original = ImageMixin.image

    def track(self, image, *args, **kwargs):
        if isinstance(image, str):
            seen.append(Path(image).name)
        return original(self, image, *args, **kwargs)

    def track_top_level(image, *args, **kwargs):
        if isinstance(image, str):
            seen.append(Path(image).name)
        return original_top_level(image, *args, **kwargs)

    original_top_level = st.image
    monkeypatch.setattr(st, "image", track_top_level)
    monkeypatch.setattr(ImageMixin, "image", track)
    path = str(ROOT / "dashboard/app.py")
    app = AppTest.from_file(path, default_timeout=20).run()
    assert not app.exception
    assert "engine_hero.webp" in seen and "cmapss-engine.jpg" not in seen

    def choose(index):
        monkeypatch.setattr(
            st, "navigation", lambda pages, **_: SimpleNamespace(run=pages[index]._page)
        )
        seen.clear()
        return AppTest.from_file(path, default_timeout=20).run()

    app = choose(1)
    assert not app.exception
    assert {
        "engine_cutaway.webp",
        "cmapss-engine.jpg",
        "temperature_sensor.webp",
        "pressure_sensor.webp",
    }.issubset(seen), [e.value for e in app.error]
    for zone, filename in (
        ("Turbines", "turbine.webp"),
        ("Compresseurs", "compressor.webp"),
        ("Soufflante", "fan.webp"),
    ):
        seen.clear()
        next(widget for widget in app.radio if widget.label == "Zone du moteur").set_value(
            zone
        ).run()
        assert not app.exception and filename in seen

    app = choose(3)
    assert not app.exception
    assert seen.count("temperature_sensor.webp") == seen.count("pressure_sensor.webp") == 1
