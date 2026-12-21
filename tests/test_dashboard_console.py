"""Contrôle l’estimation initiale et les métriques propres à la session."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

from dashboard.presentation import sensor_family, sparkline
from dashboard.simulation import simulation_history


def test_history_is_limited_to_the_observed_engine_and_cycles():
    rows = [
        {"moteur": 1, "cycle": 30, "rul_cycles": 20},
        {"moteur": 1, "cycle": 31, "rul_cycles": 22},
        {"moteur": 2, "cycle": 30, "rul_cycles": 500},
    ]
    history = simulation_history(rows, 1, 30, 40, 13)
    assert history.cycle.tolist() == [30]
    assert history.error.tolist() == [-3]
    assert "rul_actual" not in simulation_history(rows, 1, 30, 40)


def test_sensor_families_follow_the_documented_quantity():
    assert sensor_family("Ps30") == "Pressions"
    assert sensor_family("T50") == "Températures"
    assert sensor_family("W31") == "Débits"
    assert sensor_family("NRf") == "Vitesses de rotation"
    assert sensor_family("phi") == "Autres paramètres de fonctionnement"
    assert "2.00,11.00 98.00,11.00" in sparkline([4, 4])


def test_selecting_engine_estimates_once_and_keeps_real_rul_local(monkeypatch):
    st = pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(st, "navigation", lambda pages, **_: SimpleNamespace(run=pages[1]._page))
    monkeypatch.setattr(
        requests,
        "get",
        lambda *args, **kwargs: SimpleNamespace(
            status_code=200, json=lambda: {"model_ready": True}
        ),
    )
    payloads = []

    def post(url, json, timeout):
        payloads.append(json)
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {
                "rul_cycles": 21.5,
                "model_version": "test",
                "last_cycle": json["cycles"][-1]["cycle"],
            },
        )

    monkeypatch.setattr(requests, "post", post)
    path = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
    app = AppTest.from_file(str(path), default_timeout=20).run()
    assert not app.exception and len(payloads) == 1
    app.toggle[0].set_value(True).run()
    assert len(payloads) == 1
    next(widget for widget in app.selectbox if widget.label == "Moteur de test").set_value(2).run()
    assert not app.exception and len(payloads) == 2
    for payload in payloads:
        assert set(payload) == {"cycles"}
        assert [row["cycle"] for row in payload["cycles"]] == list(range(1, 31))
        assert all(set(row) == {"cycle", "sensors"} for row in payload["cycles"])
