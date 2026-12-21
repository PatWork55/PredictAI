"""Évalue les neuf modèles FD001 figés et explique le MLP sur la validation."""

from functools import partial
from hashlib import sha256
import json
from time import perf_counter_ns

import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from scripts.train_baselines import DEFAULT_INPUT, ROOT
from src.data.loader import RAW_DIR, load_rul, load_test
from src.evaluation.explainability import integrated_gradients, permutation_importance
from src.evaluation.final_evaluation import bootstrap_intervals, prepare_test_windows
from src.evaluation.metrics import regression_metrics
from src.models.features import build_features
from src.models.gru import RULGRU
from src.models.lstm import RULLSTM
from src.models.mlp import RULMLP
from src.models.transformer import RULTransformer
from src.training.experiment import prepared_hashes
from src.training.neural import TargetScaling


ARTIFACTS = ROOT / "artifacts"
OUTPUT = ARTIFACTS / "fd001_final_evaluation"
CLASSIC_NAMES = ("dummy_mean", "ridge_last", "ridge_temporal", "hgb_last", "hgb_temporal")
NETWORK_CLASSES = {"mlp": RULMLP, "lstm": RULLSTM, "gru": RULGRU, "transformer": RULTransformer}
RUL_BANDS = ("0–30", "31–60", "61–90", "91+")


def load_frozen_models():
    """Contrôle les entrées de référence et fige les empreintes des modèles avant le test."""
    hashes = prepared_hashes(DEFAULT_INPUT)
    classic_dir = ARTIFACTS / "fd001_baselines"
    config_path = classic_dir / "config.json"
    classic = json.loads(config_path.read_text(encoding="utf-8"))
    if classic["input_sha256"] != hashes or classic["prediction_floor"] != 0:
        raise ValueError(
            "La configuration des références classiques ne correspond pas au protocole."
        )
    if set(classic["models"]) != set(CLASSIC_NAMES):
        raise ValueError("Il faut exactement les cinq modèles classiques de référence.")

    files = [config_path, classic_dir / "metrics.csv", DEFAULT_INPUT / "scaler.joblib"]
    classic_models = {}
    for name in CLASSIC_NAMES:
        info = classic["models"][name]
        model_path = classic_dir / info["file"]
        files.append(model_path)
        classic_models[name] = (joblib.load(model_path), info["representation"])

    networks = {}
    common_scaling = None
    for name, factory in NETWORK_CLASSES.items():
        directory = ARTIFACTS / f"fd001_{name}"
        config_path = directory / "config.json"
        checkpoint = directory / "model_state.pt"
        files.extend((config_path, checkpoint, directory / "metrics.csv"))
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config["input_sha256"] != hashes or config["prediction_floor"] != 0:
            raise ValueError(f"Le réseau {name} diffère du protocole de validation.")
        scaling = TargetScaling(**config["target_scaling"])
        if common_scaling is not None and scaling != common_scaling:
            raise ValueError(f"La transformation de cible de {name} diffère de celle du MLP.")
        common_scaling = scaling
        model = factory().cpu()
        model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
        networks[name] = (model.eval(), scaling)

    frozen = {
        "deployment_candidate_before_test": "mlp",
        "prepared_input_sha256": hashes,
        "frozen_artifact_sha256": {
            str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest() for path in files
        },
    }
    freeze_path = OUTPUT / "frozen_models.json"
    if freeze_path.exists():
        previous = json.loads(freeze_path.read_text(encoding="utf-8"))
        if previous != frozen:
            raise ValueError("Un artefact figé a changé depuis la première évaluation.")
    else:
        freeze_path.write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    return classic_models, networks


def predict_classic(model, representation, windows):
    return np.maximum(model.predict(build_features(windows, representation)), 0)


@torch.inference_mode()
def predict_network(model, scaling, windows):
    values = model(torch.as_tensor(windows, dtype=torch.float32))
    return scaling.inverse(values).clamp_min(0).numpy()


def benchmark(predict, X):
    """Mesure l'inférence sur fenêtres standardisées après échauffement."""
    for _ in range(5):
        predict(X)
    times = []
    for _ in range(25):
        start = perf_counter_ns()
        predict(X)
        times.append((perf_counter_ns() - start) / 1e6)
    return float(np.median(times))


def evaluate_models(predictors, X, y, metadata):
    """Calcule les métriques et exporte les résidus, leurs tranches et leurs extrêmes."""
    draws = np.random.default_rng(42).integers(0, len(y), size=(10_000, len(y)))
    records, engine_predictions = [], []
    for name, predict in predictors.items():
        prediction = predict(X)
        error = prediction - y
        score_per_engine = np.expm1(np.where(error < 0, -error / 13, error / 10))
        batch_ms = benchmark(predict, X)
        records.append(
            {
                "model": name,
                "engines": len(y),
                **regression_metrics(y, prediction),
                **bootstrap_intervals(error, draws),
                "overestimated": int((error > 0).sum()),
                "underestimated": int((error < 0).sum()),
                "exact": int((error == 0).sum()),
                "bias": error.mean(),
                "batch_inference_ms": batch_ms,
                "amortized_ms_per_engine": batch_ms / len(y),
            }
        )
        engine_predictions.append(
            metadata.assign(
                model=name,
                rul_true=y,
                prediction=prediction,
                error=error,
                absolute_error=np.abs(error),
                nasa_penalty=score_per_engine,
                rul_band=pd.cut(y, [-1, 30, 60, 90, np.inf], labels=RUL_BANDS),
            )
        )

    metrics = pd.DataFrame(records)
    predictions = pd.concat(engine_predictions, ignore_index=True)
    by_rul = (
        predictions.groupby(["model", "rul_band"], observed=True, sort=False)
        .agg(
            engines=("engine_id", "size"),
            mae=("absolute_error", "mean"),
            rmse=("error", lambda errors: np.sqrt(np.square(errors).mean())),
            bias=("error", "mean"),
        )
        .reset_index()
    )
    extremes = (
        predictions.sort_values("absolute_error", ascending=False)
        .groupby("model", sort=False)
        .head(3)
    )
    for name, table in (
        ("metrics", metrics),
        ("predictions", predictions),
        ("metrics_by_rul", by_rul),
        ("extreme_errors", extremes),
    ):
        table.to_csv(OUTPUT / f"{name}.csv", index=False)
    return metrics


def explain_mlp(model, scaling, features):
    """Utilise uniquement les fenêtres tronquées de validation avec le MLP figé."""
    with np.load(DEFAULT_INPUT / "validation_truncated.npz", allow_pickle=False) as archive:
        X = archive["X"]
        y = archive["y"]
        engine_ids = archive["engine_id"]
        first_cycles = archive["first_cycle"]

    predict = partial(predict_network, model, scaling)
    baseline, changes = permutation_importance(X, y, predict)
    importance = pd.DataFrame(
        {
            "sensor": features,
            "baseline_rmse": baseline,
            "mean_delta_rmse": changes.mean(axis=0),
            "std_delta_rmse": changes.std(axis=0, ddof=1),
            "p025_delta_rmse": np.quantile(changes, 0.025, axis=0),
            "p975_delta_rmse": np.quantile(changes, 0.975, axis=0),
        }
    )
    importance.sort_values("mean_delta_rmse", ascending=False).to_csv(
        OUTPUT / "permutation_importance.csv", index=False
    )
    pd.DataFrame(changes, columns=features).to_csv(
        OUTPUT / "permutation_repeats.csv", index_label="repeat"
    )

    def raw_cycles(windows):
        return scaling.inverse(model(windows))

    windows = torch.from_numpy(X)
    attributions = integrated_gradients(raw_cycles, windows).numpy()
    with torch.inference_mode():
        baseline_prediction = raw_cycles(torch.zeros_like(windows)).numpy()
        raw_predictions = raw_cycles(windows).numpy()
    total = attributions.sum(axis=(1, 2))
    diagnostics = pd.DataFrame(
        {
            "engine_id": engine_ids,
            "first_cycle": first_cycles,
            "rul_true": y,
            "raw_prediction": raw_predictions,
            "baseline_prediction": baseline_prediction,
            "attribution_sum": total,
            "completeness_residual": raw_predictions - baseline_prediction - total,
        }
    )
    diagnostics.to_csv(OUTPUT / "integrated_gradients_diagnostics.csv", index=False)
    np.savez_compressed(
        OUTPUT / "integrated_gradients.npz",
        attributions=attributions,
        engine_id=engine_ids,
        sensors=np.asarray(features),
    )
    magnitude = np.abs(attributions)
    pd.DataFrame(
        {"sensor": features, "mean_absolute_attribution": magnitude.mean(axis=(0, 1))}
    ).to_csv(OUTPUT / "integrated_gradients_sensors.csv", index=False)
    pd.DataFrame(
        {
            "window_position": np.arange(1, X.shape[1] + 1),
            "mean_absolute_attribution": magnitude.mean(axis=(0, 2)),
        }
    ).to_csv(OUTPUT / "integrated_gradients_cycles.csv", index=False)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    protocol = (ROOT / "configs" / "fd001_final_protocol.md").read_text(encoding="utf-8")
    protocol_path = OUTPUT / "protocol.md"
    if protocol_path.exists() and protocol_path.read_text(encoding="utf-8") != protocol:
        raise ValueError("Le protocole diffère de celui déjà enregistré.")
    protocol_path.write_text(protocol, encoding="utf-8")

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        classical, networks = load_frozen_models()
        manifest = json.loads((DEFAULT_INPUT / "manifest.json").read_text(encoding="utf-8"))
        scaler = joblib.load(DEFAULT_INPUT / "scaler.joblib")
        features = manifest["features"]
        X, y, metadata = prepare_test_windows(
            load_test("FD001"),
            load_rul("FD001"),
            scaler,
            features,
            manifest["config"]["window_size"],
        )
        if X.shape != (100, 30, 15) or y.shape != (100,):
            raise ValueError(f"Dimensions officielles inattendues : X={X.shape}, y={y.shape}.")
        print(f"Test officiel : X={X.shape}, y={y.shape}.", flush=True)
        predictors = {
            name: partial(predict_classic, model, representation)
            for name, (model, representation) in classical.items()
        }
        predictors.update(
            {
                name: partial(predict_network, model, scaling)
                for name, (model, scaling) in networks.items()
            }
        )
        metrics = evaluate_models(predictors, X, y, metadata)
        explain_mlp(*networks["mlp"], features)

    summary = {
        "X_shape": X.shape,
        "y_shape": y.shape,
        "features": features,
        "minimum_observed_cycles": int(metadata.last_cycle.min()),
        "maximum_observed_cycles": int(metadata.last_cycle.max()),
        "test_source_sha256": {
            name: sha256((RAW_DIR / name).read_bytes()).hexdigest()
            for name in ("test_FD001.txt", "RUL_FD001.txt")
        },
    }
    (OUTPUT / "evaluation.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        metrics[["model", "mae", "rmse", "r2", "nasa_score", "batch_inference_ms"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
