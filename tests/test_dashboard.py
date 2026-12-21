"""Vérifie les pages et rejoue un pas de simulation dans Streamlit sans socket."""

from pathlib import Path
from types import SimpleNamespace

import pytest

st = pytest.importorskip("streamlit")
import requests
from streamlit.testing.v1 import AppTest


DASHBOARD = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


def select_page(monkeypatch, index):
    # Le harnais Streamlit ne suit pas les liens des pages définies par une fonction.
    monkeypatch.setattr(
        st, "navigation", lambda pages, **_: SimpleNamespace(run=pages[index]._page)
    )
    return AppTest.from_file(str(DASHBOARD), default_timeout=20).run()


def test_overview_displays_deployed_model():
    app = AppTest.from_file(str(DASHBOARD), default_timeout=20).run()
    assert not app.exception
    values = {metric.label: metric.value for metric in app.metric}
    assert values["Moteurs de test"] == "100"
    assert values["RMSE · cycles"] == "21,50"
    assert any("certifié" in message.value for message in app.warning)


@pytest.mark.parametrize(
    "index,title", [(2, "Comparaison des modèles"), (3, "Explicabilité du MLP")]
)
def test_results_pages_render_from_saved_artifacts(monkeypatch, index, title):
    app = select_page(monkeypatch, index)
    assert not app.exception and not app.error
    assert app.title[0].value == title
    assert app.get("vega_lite_chart")


def test_simulation_sends_only_observed_named_values(monkeypatch):
    captured = []

    def post(url, json, timeout):
        captured.append((url, json))
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {
                "rul_cycles": 51.5,
                "model_version": "test",
                "last_cycle": json["cycles"][-1]["cycle"],
            },
        )

    monkeypatch.setattr(requests, "post", post)
    app = select_page(monkeypatch, 1)
    assert not app.exception
    app.toggle[0].set_value(True).run()
    assert any(metric.label == "RUL réelle simulée" for metric in app.metric)
    app.button[0].click().run()
    assert not app.exception and not app.error
    app.button[1].click().run()
    assert not app.exception and not app.error
    assert len(captured) == 2
    for (_, payload), end in zip(captured, [30, 31]):
        assert set(payload) == {"cycles"}
        assert [row["cycle"] for row in payload["cycles"]] == list(range(end - 29, end + 1))
        assert all(
            set(row) == {"cycle", "sensors"} and len(row["sensors"]) == 15
            for row in payload["cycles"]
        )
    assert len(app.dataframe[0].value) == 2
