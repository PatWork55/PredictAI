"""Contrôle la console Streamlit, les seuils et la lecture sans Internet."""

from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse

import pytest

st = pytest.importorskip("streamlit")
import requests
from streamlit.testing.v1 import AppTest

from dashboard.simulation import api_availability, scheduled_cycle, state_for_rul


DASHBOARD = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


@pytest.mark.parametrize(
    ("rul", "expected"),
    [
        (101, "Normal"),
        (100, "Surveillance"),
        (50, "Surveillance"),
        (49, "Attention"),
        (20, "Attention"),
        (19, "Critique"),
    ],
)
def test_illustrative_boundaries(rul, expected):
    assert state_for_rul(rul, 100, 50, 20) == expected
    assert state_for_rul(101, 120, 45, 10) == "Surveillance"


def test_playback_does_not_skip_or_exceed_observations():
    assert scheduled_cycle(31, 40, 4.9, 5) is None
    assert scheduled_cycle(31, 40, 20, 5) == 32
    assert scheduled_cycle(40, 40, 20, 5) is None


def test_api_health_reports_unavailable():
    def unavailable(*_args, **_kwargs):
        raise requests.ConnectionError()

    assert not api_availability(unavailable, "http://127.0.0.1:8000")
    assert not api_availability(
        lambda *_args, **_kwargs: SimpleNamespace(status_code=503), "http://127.0.0.1:8000"
    )


def test_overview_reads_live_health_and_official_gain(monkeypatch):
    def health(url, timeout):
        assert urlparse(url).path == "/health"
        return SimpleNamespace(status_code=200, json=lambda: {"model_ready": True})

    monkeypatch.setattr(requests, "get", health)
    app = AppTest.from_file(str(DASHBOARD), default_timeout=20).run()
    assert not app.exception
    assert any("API disponible" in widget.value for widget in app.markdown)
    assert any("20,5 %" in widget.value for widget in app.success)


def test_play_pause_reset_through_real_api_without_tcp(monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from api.main import create_app

    payloads = []
    monkeypatch.setattr(st, "navigation", lambda pages, **_: SimpleNamespace(run=pages[1]._page))
    with TestClient(create_app()) as client:

        def post(url, json, timeout):
            assert urlparse(url).path == "/predict"
            payloads.append(json)
            return client.post("/predict", json=json)

        monkeypatch.setattr(requests, "post", post)
        app = AppTest.from_file(str(DASHBOARD), default_timeout=20).run()

        def button(label):
            return next(item for item in app.button if item.label == label)

        button("Démarrer").click().run()
        assert not app.exception and not app.error
        assert len(payloads) == 1
        app.session_state["playback_due"] = 0
        app.run()
        assert not app.exception and not app.error
        assert len(payloads) == 2
        for expected_end, payload in zip((30, 31), payloads):
            assert set(payload) == {"cycles"}
            assert [row["cycle"] for row in payload["cycles"]] == list(
                range(expected_end - 29, expected_end + 1)
            )
            assert all(set(row) == {"cycle", "sensors"} for row in payload["cycles"])

        button("Mettre en pause").click().run()
        app.run()
        assert len(payloads) == 2
        button("Réinitialiser").click().run()
        assert not app.exception
        assert app.slider[0].value == 30
        assert not app.session_state["predictions"]
