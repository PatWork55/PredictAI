"""Tableau de bord local pour le démonstrateur académique PredictAI."""

from base64 import b64encode
from html import escape
import json
import os
from pathlib import Path
import sys
from time import monotonic

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.presentation import (
    DEMO_VERSION,
    FAMILY_IMAGES,
    SENSOR_FAMILIES,
    find_image,
    inference_chart,
    sensor_family,
    sparkline,
)
from dashboard.simulation import (
    api_availability,
    build_payload,
    observed_prefix,
    prediction_record,
    previous_prediction,
    scheduled_cycle,
    simulation_history,
    state_for_rul,
)
from src.data.loader import load_rul, load_test


ARTIFACTS = ROOT / Path(os.environ.get("PREDICTAI_ARTIFACTS_DIR", "artifacts"))
FINAL = ARTIFACTS / "fd001_final_evaluation"
ASSETS = ROOT / "dashboard" / "assets"
IMAGES = ASSETS / "images"
API = os.environ.get("PREDICTAI_API_URL", "http://127.0.0.1:8000").rstrip("/")
LABELS = {
    "dummy_mean": "DummyRegressor",
    "ridge_last": "Ridge · dernière",
    "ridge_temporal": "Ridge · temporel",
    "hgb_last": "Boosting · dernière",
    "hgb_temporal": "Boosting · temporel",
    "mlp": "MLP",
    "lstm": "LSTM",
    "gru": "GRU",
    "transformer": "Transformer",
}
DISCLAIMER = "Démonstrateur académique · Données NASA simulées · Non certifié pour la maintenance aéronautique réelle."


@st.cache_data(show_spinner=False)
def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def read_csv(path: Path):
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def read_simulation():
    return load_test("FD001"), load_rul("FD001")


@st.cache_data(show_spinner=False)
def read_attributions():
    with np.load(FINAL / "integrated_gradients.npz", allow_pickle=False) as archive:
        return archive["attributions"], archive["engine_id"], archive["sensors"].tolist()


def request_prediction(trajectory, engine, cycle, sensors):
    """Contacte l’API sans lui transmettre l’identifiant moteur ni la cible réelle."""
    try:
        payload = build_payload(trajectory, cycle, sensors)
        response = requests.post(f"{API}/predict", json=payload, timeout=5)
        response.raise_for_status()
        record = prediction_record(engine, cycle, response.json())
    except requests.ConnectionError:
        st.error("API indisponible. Vérifiez que le service FastAPI local est démarré.")
    except requests.Timeout:
        st.error("L’API n’a pas répondu dans le délai prévu.")
    except requests.HTTPError as exc:
        st.error(f"L’API a refusé la prédiction (HTTP {exc.response.status_code}).")
    except (ValueError, KeyError) as exc:
        st.error(f"Prédiction impossible. {exc}")
    else:
        st.session_state.predictions.append(record)
        return True
    return False


def api_status_markup(available):
    label = "API disponible" if available else "API indisponible"
    style = "pa-api-up" if available else "pa-api-down"
    return f'<span class="pa-status {style}"><span aria-hidden="true">●</span> {label}</span>'


def overview():
    with st.container(key="predictai_hero"):
        hero = find_image(IMAGES, "engine_hero.webp")
        if hero:
            copy, visual = st.columns([1, 1.15], vertical_alignment="center")
            visual.image(
                str(hero), width="stretch", caption="Turboréacteur · illustration générée par IA"
            )
        else:
            copy = st.container()
        with copy:
            st.image(str(ASSETS / "icons" / "predictai.png"), width=48)
            st.title("PredictAI")
            st.markdown("**Maintenance prédictive aéronautique**")
            st.markdown(
                "Surveillance de moteurs simulés et estimation de leur durée de vie restante sur NASA C-MAPSS FD001."
            )
            st.markdown(api_status_markup(api_ready), unsafe_allow_html=True)
            if st.button("Lancer une simulation", type="primary", icon=":material/play_arrow:"):
                st.switch_page(maintenance_page)

    manifest = read_json(ARTIFACTS / "fd001_preprocessing" / "manifest.json")
    evaluation = read_json(FINAL / "evaluation.json")
    cards = st.container(key="dataset_metrics").columns(4)
    for card, label, value in zip(
        cards,
        (
            "Moteurs d’entraînement",
            "Moteurs de validation",
            "Moteurs de test",
            "Capteurs par cycle",
        ),
        (
            len(manifest["train_engine_ids"]),
            len(manifest["validation_engine_ids"]),
            evaluation["X_shape"][0],
            len(manifest["features"]),
        ),
    ):
        card.metric(label, value, border=True)

    st.subheader("MLP déployé · test officiel")
    metrics = read_csv(FINAL / "metrics.csv").set_index("model")
    row = metrics.loc["mlp"]
    classic = metrics.loc[
        [name for name in LABELS if name.startswith(("hgb_", "ridge_", "dummy_"))]
    ]
    best_classic = classic.loc[classic.rmse.idxmin()]
    gain = (1 - row.rmse / best_classic.rmse) * 100
    cards = st.container(key="model_metrics").columns(4)
    for card, label, value, fmt in zip(
        cards,
        ("MAE · cycles", "RMSE · cycles", "R²", "Score NASA"),
        (row.mae, row.rmse, row.r2, row.nasa_score),
        (".2f", ".2f", ".3f", ".2f"),
    ):
        card.metric(label, format(value, fmt).replace(".", ","), border=True)
    gain_label = f"{gain:.1f}".replace(".", ",")
    classic_label = f"{best_classic.rmse:.2f}".replace(".", ",")
    st.success(
        f"RMSE réduite de {gain_label} % par rapport au meilleur modèle classique sur le test FD001 "
        f"({LABELS[best_classic.name]}, {classic_label} cycles)."
    )

    official = read_csv(FINAL / "metrics.csv")
    quality_path = ASSETS / "verification.json"
    quality = read_json(quality_path).get("passed") if quality_path.is_file() else None
    cols = st.container(key="model_metrics_overview").columns(3)
    cols[0].metric("Configurations comparées", len(official), border=True)
    cols[1].metric(
        "Architectures de Deep Learning",
        len(
            [
                name
                for name in ("mlp", "lstm", "gru", "transformer")
                if name in official.model.values
            ]
        ),
        border=True,
    )
    cols[2].metric(
        "Tests réussis · dernière vérification",
        quality if quality is not None else "—",
        border=True,
    )
    st.caption(
        "C-MAPSS comprend les sous-ensembles FD001 à FD004. PredictAI utilise uniquement FD001 "
        "et conserve 15 des 21 mesures de capteurs disponibles."
    )
    st.subheader("Des mesures à la surveillance")
    tiles = (
        ("Acquisition des données", "15 mesures sur 30 cycles"),
        ("Prétraitement", "Standardisation"),
        ("Deep Learning", "Inférence du MLP"),
        ("Prédiction de la RUL", "Cycles restants estimés"),
        ("Surveillance du moteur", "Rejeu des observations"),
    )
    st.markdown(
        '<div class="pa-pipeline">'
        + "".join(
            f'<div class="pa-tile"><strong>{title}</strong><small>{detail}</small></div>'
            for title, detail in tiles
        )
        + "</div>",
        unsafe_allow_html=True,
    )


def rul_display(value, thresholds):
    normal, monitoring, attention = thresholds
    state = state_for_rul(value, *thresholds)
    palette = {
        "Normal": "#08766C",
        "Surveillance": "#305D89",
        "Attention": "#8C5400",
        "Critique": "#A72F45",
    }
    st.markdown(
        f'<div class="pa-state" style="color:{palette[state]}">État illustratif · '
        f"<strong>{state}</strong></div>",
        unsafe_allow_html=True,
    )
    maximum = max(normal + 25, np.ceil(value / 25) * 25)
    bands = pd.DataFrame(
        {
            "start": [0, attention, monitoring, normal],
            "end": [attention, monitoring, normal, maximum],
            "état": list(reversed(palette)),
        }
    )
    base = (
        alt.Chart(bands)
        .mark_bar(size=14, opacity=0.32)
        .encode(
            x=alt.X(
                "start:Q",
                axis=alt.Axis(title="RUL en cycles"),
                scale=alt.Scale(domain=[0, maximum]),
            ),
            x2="end:Q",
            color=alt.Color(
                "état:N",
                scale=alt.Scale(domain=list(palette), range=list(palette.values())),
                legend=None,
            ),
            tooltip=["état:N", "start:Q", "end:Q"],
        )
    )
    marker = (
        alt.Chart(pd.DataFrame({"rul": [value]}))
        .mark_tick(color="#0B1729", thickness=3, size=24)
        .encode(
            x="rul:Q", tooltip=[alt.Tooltip("rul:Q", title="RUL estimée (cycles)", format=".1f")]
        )
    )
    st.altair_chart((base + marker).properties(height=34), width="stretch")


def engine_panel(column, catalog):
    """Présente l’illustration et les zones documentées."""
    with column.container(key="engine_panel", border=True):
        photo = find_image(IMAGES, "engine_cutaway.webp")
        if photo:
            st.image(
                str(photo), width="stretch", caption="Coupe du moteur · illustration générée par IA"
            )
        else:
            st.caption("Coupe de référence disponible dans la section scientifique NASA.")
        zones = ["Toutes les zones", *catalog.zone.drop_duplicates().tolist()]
        zone = st.radio("Zone du moteur", zones, horizontal=True)
        available = catalog if zone == zones[0] else catalog[catalog.zone.eq(zone)]
        sensor = st.selectbox(
            "Capteur à visualiser",
            available.index.tolist(),
            index=available.index.tolist().index("sensor_4")
            if "sensor_4" in available.index
            else 0,
            format_func=lambda key: (
                f"{catalog.loc[key, 'symbol']} · {catalog.loc[key, 'name']} ({key})"
            ),
        )
        info = catalog.loc[sensor]
        st.caption(
            f"{info.component or zone} · {info.position or 'Position physique non précisée'}"
        )
        component = {
            "Turbines": ("turbine.webp", "Turbine"),
            "Compresseurs": ("compressor.webp", "Compresseur axial"),
            "Soufflante": ("fan.webp", "Soufflante"),
        }.get(info.zone if zone == zones[0] else zone)
        if component:
            filename, label = component
            illustration = find_image(IMAGES, filename)
            if illustration:
                st.image(
                    str(illustration), width=144, caption=f"{label} · illustration générée par IA"
                )
        return sensor, info


def sensor_monitor(observed, catalog, sensor, info):
    st.subheader("Surveillance des capteurs")
    chart = (
        alt.Chart(observed[["cycle", sensor]])
        .mark_line(color="#007E76", strokeWidth=2)
        .encode(
            x=alt.X(
                "cycle:Q",
                title="Cycle observé",
                scale=alt.Scale(domain=[1, int(observed.cycle.iloc[-1])], nice=False),
            ),
            y=alt.Y(
                f"{sensor}:Q", title=f"{info.symbol} · {info.unit}", scale=alt.Scale(zero=False)
            ),
            tooltip=[
                alt.Tooltip("cycle:Q", title="Cycle"),
                alt.Tooltip(f"{sensor}:Q", title=info["name"], format=".4f"),
            ],
        )
    )
    st.altair_chart(chart.properties(height=215), width="stretch")
    st.caption(
        "Variations par rapport au cycle précédent. Les mini-courbes couvrent les 30 derniers cycles "
        "observés et utilisent une échelle propre à chaque mesure."
    )
    for family, icon in zip(SENSOR_FAMILIES, ("T", "P", "N", "W", "Σ")):
        group = catalog[catalog.symbol.map(sensor_family).eq(family)]
        if group.empty:
            continue
        st.markdown(f'<h3 class="pa-family">{escape(family)}</h3>', unsafe_allow_html=True)
        if family in ("Températures", "Pressions"):
            photo = find_image(IMAGES, FAMILY_IMAGES[family][0])
            if photo:
                st.image(str(photo), width=80, caption="Illustration générée par IA")
        tiles = []
        for key, row in group.iterrows():
            series = observed[key]
            value, change = series.iloc[-1], series.iloc[-1] - series.iloc[-2]
            unit = "" if row.unit == "sans unité" else row.unit
            tiles.append(
                f'<article class="pa-tile pa-measure"><span class="pa-family-icon" aria-hidden="true">{icon}</span><small>{escape(row.symbol)} · {escape(key)}</small>'
                f"<small>{escape(row['name'])}</small><strong>{value:.5g} <span>{escape(unit)}</span></strong>"
                f"{sparkline(series.tail(30))}<small>Δ {change:+.5g} {escape(unit)}</small></article>"
            )
        st.markdown('<div class="pa-sensors">' + "".join(tiles) + "</div>", unsafe_allow_html=True)


def history_panel(history, cycle, last_cycle, thresholds):
    st.subheader("Historique des prédictions")
    if history.empty:
        st.caption("L’historique s’affichera après la première estimation.")
        return
    names = {"rul_cycles": "Estimée", "rul_actual": "Réelle simulée"}
    series = history.rename(columns=names).melt(
        id_vars="cycle",
        value_vars=[label for key, label in names.items() if key in history],
        var_name="Série",
        value_name="RUL",
    )
    x = alt.X(
        "cycle:Q",
        title="Cycle observé",
        scale=alt.Scale(domain=[30, max(31, min(cycle, last_cycle))], nice=False),
    )
    trace = (
        alt.Chart(series)
        .mark_line(point=True, strokeWidth=2)
        .encode(
            x=x,
            y=alt.Y("RUL:Q", title="RUL (cycles)"),
            color=alt.Color(
                "Série:N",
                scale=alt.Scale(domain=list(names.values()), range=["#007E76", "#436584"]),
            ),
            tooltip=["cycle:Q", "Série:N", alt.Tooltip("RUL:Q", format=".2f")],
        )
    )
    current = (
        alt.Chart(pd.DataFrame({"cycle": [cycle]}))
        .mark_rule(color="#0B1729", strokeDash=[3, 3], opacity=0.55)
        .encode(x=x, tooltip=[alt.Tooltip("cycle:Q", title="Cycle actuel")])
    )
    chart = trace + current
    if thresholds:
        limits = pd.DataFrame(
            {"seuil": list(thresholds), "état": ["Normal", "Surveillance", "Attention"]}
        )
        chart += (
            alt.Chart(limits)
            .mark_rule(color="#93672E", strokeDash=[5, 5], opacity=0.43)
            .encode(y=alt.Y("seuil:Q", title="RUL (cycles)"), tooltip=["état:N", "seuil:Q"])
        )
    st.altair_chart(chart.properties(height=205), width="stretch")
    if "error" in history:
        current_error = history.loc[history.cycle.eq(cycle), "error"]
        value = f"{current_error.iloc[0]:+.2f}" if not current_error.empty else "—"
        st.caption(
            f"Simulation de cette session · erreur au cycle actuel : {value} cycles · "
            f"MAE : {history.error.abs().mean():.2f} cycles sur {len(history)} cycles évalués. "
            "Les résultats officiels figurent dans la comparaison des modèles."
        )
    st.dataframe(
        history.iloc[::-1]
        .rename(
            columns={
                "moteur": "Moteur",
                "cycle": "Cycle",
                "rul_cycles": "RUL estimée (cycles)",
                "rul_actual": "RUL réelle simulée",
                "error": "Erreur (cycles)",
                "version": "Version du modèle",
                "heure": "Heure",
            }
        )
        .round(2),
        hide_index=True,
        width="stretch",
    )


def nasa_reference():
    with st.expander("Coupe scientifique NASA · repères fonctionnels"):
        reference = find_image(IMAGES, "cmapss-engine.jpg")
        if reference:
            st.image(str(reference), width=600)
        st.caption(
            "Figure 1, NASA C-MAPSS. Ces repères situent des fonctions documentées du moteur."
        )
        st.markdown(
            "- **Soufflante** · entraîne le flux entrant et alimente la dérivation.\n"
            "- **Compresseurs BP puis HP (LPC, HPC)** · compriment l’air du flux primaire.\n"
            "- **Chambre de combustion** · mélange l’air comprimé au carburant et fournit des gaz chauds.\n"
            "- **Turbines HP puis BP (HPT, LPT)** · extraient l’énergie des gaz pour entraîner les corps tournants."
            "\n\n[Rapport NASA et figure 1](https://ntrs.nasa.gov/citations/20090029214)"
        )


def maintenance():
    st.title("Maintenance prédictive")
    state = st.session_state
    state.fragment_speed = state.get("simulation_speed", 1.0)
    interval = 1 / state.fragment_speed if state.get("playing_engine") is not None else None
    st.fragment(maintenance_console, run_every=interval)()


def maintenance_console():
    frame, rul = read_simulation()
    sensors = read_json(ARTIFACTS / "fd001_preprocessing" / "manifest.json")["features"]
    catalog = sensor_catalog().loc[sensors]
    state = st.session_state
    state.setdefault("predictions", [])
    panel = st.container(key="watch_panel")
    controls = st.container(key="simulation_controls", border=True)
    left, right, speed_col = controls.columns([1, 1.25, 1])
    engine = left.selectbox("Moteur de test", sorted(frame.engine_id.unique().tolist()))
    trajectory = frame.loc[frame.engine_id.eq(engine)]
    last_cycle = int(trajectory.cycle.max())
    if last_cycle < 30:
        st.error("Ce moteur possède moins de 30 cycles observés.")
        return

    changed = state.get("console_engine") != engine
    was_playing = state.get("playing_engine") is not None
    state.console_engine = engine
    cycle_key = f"observed_{engine}"
    if changed:
        state.pop("playing_engine", None)
        state.pop("paused_engine", None)
        state.pop("prediction_failed", None)
    if state.pop("reset_engine", None) == engine:
        state[cycle_key] = 30
    step = state.pop("next_prediction", None)
    playing = state.get("playing_engine") == engine
    following = None
    if step and step[0] == engine:
        following = step[1]
    elif playing:
        following = scheduled_cycle(
            state.get(cycle_key, 30), last_cycle, monotonic(), state.playback_due
        )
    if following is not None:
        state[cycle_key] = following

    if last_cycle == 30:
        cycle = 30
        right.write("Cycle observé · 30")
    else:
        cycle = right.slider("Cycle observé", 30, last_cycle, key=cycle_key, disabled=playing)
    speed = speed_col.select_slider(
        "Vitesse de simulation",
        options=[0.5, 1.0, 2.0, 4.0],
        key="simulation_speed",
        value=1.0,
        format_func=lambda value: f"{value:g} cycle/s",
    )
    if playing and speed != state.fragment_speed:
        state.playback_due = monotonic() + 1 / speed
        st.rerun()
    show_actual = controls.toggle("Afficher la RUL réelle simulée", value=False)
    first, second, play, pause, reset = controls.columns([1.13, 1.4, 1, 1.22, 1.06])
    predict = first.button("Estimer la RUL", type="primary", width="stretch")
    second.button(
        "Cycle suivant + estimer",
        disabled=cycle == last_cycle or playing,
        width="stretch",
        on_click=queue_step,
        args=(engine, cycle + 1),
    )
    start = play.button(
        "Démarrer",
        icon=":material/play_arrow:",
        disabled=playing or cycle == last_cycle,
        width="stretch",
    )
    if pause.button(
        "Mettre en pause", icon=":material/pause:", disabled=not playing, width="stretch"
    ):
        state.pop("playing_engine", None)
        state.paused_engine = engine
        st.rerun()
    if reset.button("Réinitialiser", icon=":material/restart_alt:", width="stretch"):
        state.pop("playing_engine", None)
        state.pop("paused_engine", None)
        state.pop("prediction_failed", None)
        state.reset_engine = engine
        state.predictions = [row for row in state.predictions if row["moteur"] != engine]
        st.rerun()

    record = previous_prediction(state.predictions, engine, cycle)
    auto = changed and api_ready
    attempted = predict or start or following is not None or auto
    if attempted and record is None:
        request_prediction(trajectory, engine, cycle, sensors)
        record = previous_prediction(state.predictions, engine, cycle)
        state.prediction_failed = record is None
        if record:
            state.console_api_ready = True
    if start and record is not None and cycle < last_cycle:
        state.playing_engine = engine
        state.pop("paused_engine", None)
        state.playback_due = monotonic() + 1 / speed
        st.rerun()
    if playing and (cycle == last_cycle or (attempted and record is None)):
        state.pop("playing_engine", None)
        st.rerun()
    if playing and following is not None:
        state.playback_due = monotonic() + 1 / speed

    with controls.expander("Seuils d’état illustratifs"):
        cols = st.columns(3)
        normal = cols[0].number_input(
            "Limite haute de surveillance", min_value=1, value=100, step=1
        )
        monitoring = cols[1].number_input(
            "Limite basse de surveillance", min_value=1, value=50, step=1
        )
        attention = cols[2].number_input("Limite basse d’attention", min_value=0, value=20, step=1)
    thresholds = (normal, monitoring, attention) if 0 <= attention < monitoring < normal else None
    if thresholds is None:
        controls.error("Les trois seuils doivent être strictement croissants.")
    status = console_status(
        cycle,
        last_cycle,
        playing,
        state.get("paused_engine") == engine,
        (api_ready or state.get("console_api_ready", False)) and not state.get("prediction_failed"),
    )
    visual, readings = panel.columns([1.85, 1])
    sensor, info = engine_panel(visual, catalog)
    estimate = record["rul_cycles"] if record else None
    observed = observed_prefix(trajectory, cycle)
    with readings.container(key="telemetry_panel", border=True):
        st.markdown(
            f'<p class="pa-engine-id">FD001 · Moteur {engine:03d}</p>', unsafe_allow_html=True
        )
        motion = '<span class="pa-rotor" aria-hidden="true"></span>' if playing else ""
        st.markdown(
            f'<span class="pa-console-state">{motion}{escape(status)}</span>',
            unsafe_allow_html=True,
        )
        if playing:
            st.caption("Animation illustrative de la lecture.")
        st.metric("RUL estimée", f"{estimate:.1f} cycles" if estimate is not None else "—")
        if estimate is not None and thresholds:
            rul_display(estimate, thresholds)
        st.metric("Cycle observé", cycle, help=f"Fenêtre des cycles {cycle - 29} à {cycle}.")
        st.metric(f"{info.symbol} · {sensor}", f"{observed[sensor].iloc[-1]:.5g} {info.unit}")
        if show_actual:
            st.metric("RUL réelle simulée", f"{int(rul.loc[engine]) + last_cycle - cycle} cycles")
        st.caption("Seuils d’état illustratifs, sans valeur normative aéronautique.")
    if state.get("prediction_failed") or status == "API indisponible":
        controls.caption(
            "API indisponible pour la console. L’estimation manuelle permet une nouvelle tentative."
        )
    if changed and was_playing:
        st.rerun()
    sensor_monitor(observed, catalog, sensor, info)
    final_rul = int(rul.loc[engine]) if show_actual else None
    history_panel(
        simulation_history(state.predictions, engine, cycle, last_cycle, final_rul),
        cycle,
        last_cycle,
        thresholds,
    )
    nasa_reference()


def queue_step(engine, cycle):
    st.session_state.next_prediction = (engine, cycle)


def console_status(cycle, last_cycle, playing, paused, available):
    if not available:
        return "API indisponible"
    if cycle == last_cycle:
        return "Trajectoire terminée"
    if playing:
        return "En cours"
    return "En pause" if paused else "En attente"


def comparison():
    st.title("Comparaison des modèles")
    metrics = read_csv(FINAL / "metrics.csv").copy()
    baseline = read_csv(ARTIFACTS / "fd001_baselines" / "metrics.csv")
    training = (
        baseline.loc[baseline.split.eq("validation")].set_index("model").fit_seconds.to_dict()
    )
    parameters = {}
    for model in ("mlp", "lstm", "gru", "transformer"):
        config = read_json(ARTIFACTS / f"fd001_{model}" / "config.json")
        training[model] = config["fit_seconds"]
        parameters[model] = config["parameters"]
    metrics["Modèle"] = metrics.model.map(LABELS)
    metrics["Paramètres"] = metrics.model.map(parameters).astype("Int64")
    metrics["Entraînement (s)"] = metrics.model.map(training)
    names = {
        "mae": "MAE (cycles)",
        "rmse": "RMSE (cycles)",
        "r2": "R²",
        "nasa_score": "Score NASA",
        "batch_inference_ms": "Inférence de 100 fenêtres (ms)",
    }
    table = metrics.rename(columns=names)
    networks = metrics[metrics.model.isin(parameters)]
    cards = st.container(key="winner_metrics").columns(4)
    for card, label, best_rows, field, unit in (
        (cards[0], "Meilleure RMSE", metrics, "rmse", "cycles"),
        (cards[1], "Meilleure MAE", metrics, "mae", "cycles"),
        (cards[2], "Meilleur score NASA", metrics, "nasa_score", "points"),
        (cards[3], "Réseau le plus rapide", networks, "batch_inference_ms", "ms / lot"),
    ):
        winner = best_rows.loc[best_rows[field].idxmin()]
        card.metric(label, winner["Modèle"], help=f"{winner[field]:.2f} {unit}", border=True)

    st.subheader("Compromis entre précision et temps d’inférence")
    st.altair_chart(inference_chart(metrics), width="stretch")
    st.subheader("Résultats des neuf configurations")
    display_table = table[["Modèle", *names.values(), "Paramètres", "Entraînement (s)"]].round(3)
    emphasized = display_table.style.highlight_min(
        subset=[names[k] for k in ("mae", "rmse", "nasa_score", "batch_inference_ms")],
        color="#C9F0EA",
    ).highlight_max(subset=["R²"], color="#C9F0EA")
    st.dataframe(emphasized, hide_index=True, width="stretch")
    st.caption(
        "Le nombre de paramètres est affiché pour les réseaux de neurones. "
        "L’inférence est mesurée sur CPU, par lot de 100 fenêtres standardisées."
    )

    metric = st.selectbox("Métrique à afficher", list(names.values()))
    field = next(key for key, value in names.items() if value == metric)
    points = metrics.assign(value=metrics[field])
    bars = (
        alt.Chart(points)
        .mark_bar(cornerRadiusEnd=3)
        .encode(
            x=alt.X("value:Q", title=metric),
            y=alt.Y("Modèle:N", sort="-x" if field == "r2" else "x", title=None),
            color=alt.condition(
                alt.datum.model == "mlp", alt.value("#007d78"), alt.value("#48647a")
            ),
            tooltip=["Modèle:N", alt.Tooltip("value:Q", title=metric, format=".3f")],
        )
        .properties(height=320)
    )
    st.altair_chart(bars, width="stretch")

    st.subheader("Architectures des réseaux")
    descriptions = {
        "mlp": "Aplatit les 30 cycles et applique deux couches denses cachées de tailles 128 et 64.",
        "lstm": "Lit les 30 cycles dans l’ordre et transmet le dernier état caché de taille 64.",
        "gru": "Lit les 30 cycles avec une unité récurrente à deux portes et un état de taille 64.",
        "transformer": "Projette vers 32 dimensions, ajoute la position et applique deux blocs. "
        "La prédiction utilise la représentation du dernier cycle observé.",
    }
    for offset in (0, 2):
        for key, column in zip(list(descriptions)[offset : offset + 2], st.columns(2)):
            with column.container(border=True):
                st.image(str(ASSETS / "diagrams" / f"{key}.png"), width="stretch")
                row = metrics.loc[metrics.model.eq(key)].iloc[0]
                st.markdown(
                    f"**{parameters[key]:,} paramètres** · RMSE {row.rmse:.2f} cycles".replace(
                        ",", " "
                    )
                )
                st.caption(descriptions[key])
    st.caption(
        "Le graphique rapproche la précision et la rapidité. Vers la gauche, le lot est traité plus vite. "
        "Vers le bas, la RMSE est plus faible."
    )


def explainability():
    st.title("Explicabilité du MLP")
    st.write(
        "Ces analyses utilisent uniquement les 20 moteurs de validation tronquée. "
        "Elles décrivent le comportement du modèle et n’établissent pas de relation causale."
    )
    st.subheader("Importance par permutation")
    importance = read_csv(FINAL / "permutation_importance.csv")
    catalog = sensor_catalog()
    for card, item in zip(st.columns(3), importance.head(3).itertuples(index=False)):
        info = catalog.loc[item.sensor]
        with card:
            st.metric(
                f"{info.symbol} · {item.sensor}",
                f"+{item.mean_delta_rmse:.2f} cycles",
                help=f"{info['name']}. Hausse moyenne de la RMSE quand on permute la série de ce capteur.",
                border=True,
            )
            filename = {"T50": "temperature_sensor.webp", "P30": "pressure_sensor.webp"}.get(
                info.symbol
            )
            photo = find_image(IMAGES, filename) if filename else None
            if photo:
                label = (
                    "Exemple partagé pour P30 et Ps30"
                    if info.symbol == "P30"
                    else "Exemple pour T50"
                )
                st.image(str(photo), width=132, caption=f"{label} · illustration générée par IA")
            st.caption(f"{info['name']} · {info.component or 'composant non précisé'}")

    with st.expander("Situer ces mesures sur le moteur"):
        drawing, notes = st.columns([1.3, 1])
        nasa = find_image(IMAGES, "cmapss-engine.jpg")
        if nasa is not None:
            drawing.image(str(nasa), width="stretch")
        else:
            drawing.markdown(
                "[Coupe fonctionnelle C-MAPSS](https://ntrs.nasa.gov/citations/20090029214)"
            )
        notes.write(
            "T50 décrit la sortie de la turbine basse pression. P30 et Ps30 décrivent "
            "respectivement les pressions totale et statique en sortie du compresseur haute pression."
        )
        notes.caption(
            "Coupe fonctionnelle C-MAPSS, figure 1. Les contributions du MLP ne localisent pas une panne."
        )
    importance = importance.assign(mesure=importance.sensor.map(catalog.name))
    base = alt.Chart(importance).encode(
        y=alt.Y("sensor:N", sort=importance.sensor.tolist(), title="Capteur"),
    )
    intervals = base.mark_rule(color="#587287").encode(
        x="p025_delta_rmse:Q", x2="p975_delta_rmse:Q"
    )
    points = base.mark_point(color="#007d78", filled=True, size=65).encode(
        x=alt.X("mean_delta_rmse:Q", title="Hausse de RMSE (cycles)"),
        tooltip=[
            "sensor:N",
            alt.Tooltip("mesure:N", title="Mesure documentée"),
            alt.Tooltip("mean_delta_rmse:Q", format=".2f"),
            alt.Tooltip("p025_delta_rmse:Q", format=".2f"),
            alt.Tooltip("p975_delta_rmse:Q", format=".2f"),
        ],
    )
    zero = (
        alt.Chart(pd.DataFrame({"zero": [0]}))
        .mark_rule(strokeDash=[4, 4], color="#48647a")
        .encode(x="zero:Q")
    )
    st.altair_chart((intervals + points + zero).properties(height=350), width="stretch")
    st.caption(
        "La permutation déplace les 30 mesures d’un capteur entre moteurs. "
        "Les segments couvrent les percentiles 2,5 et 97,5 des 100 permutations."
    )

    st.subheader("Gradients intégrés par moteur")
    attributions, engines, sensors = read_attributions()
    engine = st.selectbox("Moteur de validation", engines.tolist())
    index = int(np.flatnonzero(engines == engine)[0])
    heat = pd.DataFrame(attributions[index], columns=sensors).assign(cycle=np.arange(1, 31))
    heat = heat.melt(id_vars="cycle", var_name="capteur", value_name="contribution")
    heat["mesure"] = heat.capteur.map(catalog.name)
    limit = float(np.abs(attributions).max())
    chart = (
        alt.Chart(heat)
        .mark_rect()
        .encode(
            x=alt.X("capteur:N", sort=sensors, title="Capteur"),
            y=alt.Y("cycle:O", sort="ascending", title="Position dans la fenêtre"),
            color=alt.Color(
                "contribution:Q",
                title="Contribution (cycles)",
                scale=alt.Scale(domain=[-limit, limit], scheme="redblue", reverse=True),
            ),
            tooltip=[
                "capteur:N",
                alt.Tooltip("mesure:N", title="Mesure documentée"),
                "cycle:O",
                alt.Tooltip("contribution:Q", format=".3f"),
            ],
        )
        .properties(height=390)
    )
    st.altair_chart(chart, width="stretch")
    st.caption(
        "La référence est une fenêtre standardisée nulle. Une contribution positive augmente "
        "la prédiction par rapport à cette référence. Les corrélations entre capteurs "
        "et le choix de la référence influencent ces attributions."
    )


def sensor_catalog():
    return read_csv(ASSETS / "sensors.csv").fillna("").set_index("id")


logo = ASSETS / "icons" / "predictai.png"
st.set_page_config(page_title="PredictAI", layout="wide", page_icon=str(logo))
st.logo(str(logo), size="large")
style = (ASSETS / "style.css").read_text(encoding="utf-8")
st.markdown(f"<style>{style}</style>", unsafe_allow_html=True)
api_ready = api_availability(requests.get, API)
with st.sidebar:
    logo_uri = b64encode(logo.read_bytes()).decode("ascii")
    st.markdown(
        f'<div class="pa-brand"><img src="data:image/png;base64,{logo_uri}" alt="">'
        f"<div><strong>PredictAI</strong><small>Démonstrateur {DEMO_VERSION}</small></div></div>",
        unsafe_allow_html=True,
    )
    st.markdown(api_status_markup(api_ready), unsafe_allow_html=True)
with st.container(key="scientific_notice"):
    st.warning(DISCLAIMER)
maintenance_page = st.Page(
    maintenance, title="Maintenance prédictive", icon=":material/monitoring:"
)
navigation = st.navigation(
    [
        st.Page(overview, title="Vue d’ensemble", icon=":material/dashboard:", default=True),
        maintenance_page,
        st.Page(comparison, title="Comparaison des modèles", icon=":material/leaderboard:"),
        st.Page(explainability, title="Explicabilité", icon=":material/insights:"),
    ],
    position="sidebar",
)
try:
    navigation.run()
except FileNotFoundError:
    st.error(
        "Un fichier NASA ou un artefact de PredictAI manque. Consultez le README pour vérifier les chemins."
    )
