# PredictAI — Maintenance prédictive aéronautique

PredictAI estime la **durée de vie utile restante** (*Remaining Useful Life*, RUL) d’un turboréacteur simulé à partir de ses 30 derniers cycles observés. Le projet compare neuf configurations sur NASA C-MAPSS FD001, puis sert le modèle MLP figé sur CPU via FastAPI et Streamlit. Le démonstrateur démarre sans réentraînement.

## Objectifs métier

- Estimer le nombre de cycles restants pour aider à prioriser l’examen des moteurs.
- Suivre l’évolution de l’estimation lors du rejeu d’une trajectoire et examiner les mesures associées.
- Comparer les erreurs des modèles, notamment les surestimations de RUL, qui peuvent retarder une intervention.
- Expliquer le comportement du modèle et suivre la disponibilité et la latence du service de prédiction.

## Aperçus

![Schéma du réseau MLP déployé par PredictAI](dashboard/assets/diagrams/mlp.png)

![Valeurs réelles et prédictions des modèles sur le test FD001](artifacts/fd001_final_evaluation/actual_vs_predicted.png)

[Illustration du turboréacteur utilisée dans la console](dashboard/assets/images/engine_hero.webp) · [Graphique des gradients intégrés](artifacts/fd001_final_evaluation/integrated_gradients_summary.png) · [Crédits visuels](dashboard/assets/credits.md)

## Architecture

```mermaid
flowchart LR
    NASA["NASA C-MAPSS FD001"] --> UI["Streamlit · rejeu et résultats"]
    UI -->|"30 cycles observés · POST /predict"| API["FastAPI · validation"]
    API --> S["Ordre des capteurs et standardisation"]
    S --> M["MLP PyTorch · CPU"]
    M -->|"RUL en cycles"| API
    API --> UI
    F["Instantané FD001 figé"] --> UI
    F --> API
    F -. "import des expériences" .-> ML["MLflow · profil mlops"]
    API -. "/metrics" .-> PROM["Prometheus · profil monitoring"]
    PROM --> GRAF["Grafana · supervision"]
```

La console rejoue des trajectoires enregistrées. Elle conserve localement la RUL officielle pour les comparaisons. FastAPI reçoit uniquement les mesures des cycles observés. Compose monte les fichiers nécessaires en lecture seule et Streamlit appelle l’API par le réseau privé Docker.

## Résultats sur le test FD001

La MAE (erreur absolue moyenne) et la RMSE (racine de l’erreur quadratique moyenne) sont exprimées en cycles. Les neuf configurations sont évaluées sur les mêmes 100 moteurs. Le score NASA pénalise davantage la surestimation de la durée restante. Le **MLP réduit la RMSE de 20,5 %** face au meilleur modèle classique en RMSE, le boosting avec caractéristiques temporelles.

| Configuration | MAE | RMSE | R² | Score NASA |
| --- | ---: | ---: | ---: | ---: |
| DummyRegressor | 36,99 | 46,52 | -0,253 | 86601,01 |
| Ridge · dernière observation | 21,81 | 27,63 | 0,558 | 5698,70 |
| Ridge · temporel | 22,30 | 27,60 | 0,559 | 6852,52 |
| HistGradientBoosting · dernière observation | 20,59 | 29,30 | 0,503 | 22817,61 |
| HistGradientBoosting · temporel | 18,51 | 27,06 | 0,576 | 9711,92 |
| MLP | 16,63 | 21,50 | 0,732 | 2349,66 |
| LSTM | 16,45 | 24,31 | 0,658 | 12165,20 |
| GRU | 15,78 | 23,23 | 0,688 | 6708,94 |
| Transformer | 17,07 | 23,57 | 0,678 | 3597,11 |

Les réseaux sont le **MLP** dense (66 049 paramètres), le **LSTM** (20 801), le **GRU** (15 617) et le **Transformer Encoder** (17 633). Les [sorties de l’évaluation finale](artifacts/fd001_final_evaluation/) détaillent les erreurs extrêmes, les intervalles et les attributions.

Les résultats de référence sont dans [le CSV de l’évaluation finale](artifacts/fd001_final_evaluation/metrics.csv). Les 100 moteurs d’entraînement sont séparés par moteur en 80 pour l’ajustement et 20 pour la validation. Le scaler et la sélection des 15 capteurs sont ajustés sur l’entraînement. Le MLP est retenu sur la validation avant l’ouverture du test officiel, évalué sur la dernière fenêtre de chaque moteur. Les intervalles sont estimés par rééchantillonnage des moteurs. Les graphiques d’explicabilité utilisent la permutation de séries et les gradients intégrés sur les 20 moteurs tronqués de validation.

## Technologies

| Usage | Technologies |
| --- | --- |
| Données et modèles | Python 3.12, NumPy, pandas, scikit-learn, PyTorch CPU, Jupyter |
| Démonstrateur | FastAPI, Pydantic, Uvicorn, Streamlit |
| Exécution et qualité | Docker Compose, pytest, Ruff, GitHub Actions |
| Services facultatifs locaux | MLflow avec SQLite, Prometheus et Grafana |

## Installation et démarrage avec Docker

Installer Docker Engine et le plugin Compose, puis ouvrir un terminal à la racine du dépôt. [Installation Docker sur Ubuntu](https://docs.docker.com/engine/install/ubuntu/)

```bash
docker info
bash scripts/prepare_data.sh
docker compose up -d --build --wait
bash scripts/check_compose.sh
```

Ouvrir la [console Streamlit](http://127.0.0.1:8501) ou la [documentation interactive de l’API](http://127.0.0.1:8000/docs). Pour arrêter les services, exécuter `docker compose down`.

Le script prépare les données depuis l’archive NASA officielle et vérifie leurs empreintes. Il accepte aussi une archive locale via `bash scripts/prepare_data.sh --archive /chemin/CMAPSSData.zip`. Les données brutes restent sur l’hôte et hors de Git. Le démarrage et les tests utilisent l’instantané FD001 figé dans `artifacts/`. La disponibilité de cet instantané dépend du périmètre de redistribution autorisé. Les chemins et ports locaux sont configurables dans [.env.example](.env.example).

Après la préparation initiale, `docker compose up -d --no-build --wait` réutilise les images locales. Le test de fumée compare une prédiction HTTP à la référence du moteur 78 et vérifie la santé des services.

## Vérification et reproduction

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-ci.txt
python scripts/download_data.py --verify-only
python scripts/verify_science.py
python -m pytest -q --strict-config --strict-markers
```

L’intégrité des poids, du scaler et des entrées préparées est contrôlée par 24 empreintes. Les scripts d’expérience et le [protocole FD001](configs/fd001_final_protocol.md) documentent la reproduction. Pour reproduire les entraînements, utiliser une copie de travail distincte afin de préserver les résultats de référence. Le [guide CI](docs/CI.md) détaille les trois workflows. Les profils facultatifs sont documentés dans les guides [MLflow](docs/MLFLOW.md) et [Monitoring](docs/MONITORING.md).

## Limites et droits

- FD001 couvre un régime et un mode de dégradation simulés. Le modèle a besoin de 30 cycles consécutifs et peut surestimer la durée restante. Le projet est un démonstrateur et les seuils de la console sont illustratifs. Une utilisation aéronautique réelle demanderait une validation dédiée.
- Les attributions aident à examiner le comportement du réseau. Les métriques Prometheus décrivent l’état technique du service. La performance prédictive en exploitation exigerait des cibles réelles.
- La [licence MIT](LICENSE) couvre le code et la documentation originaux. Les données, l’instantané scientifique et certains visuels relèvent des conditions décrites dans les [avis de tiers](THIRD_PARTY_NOTICES.md) et l’[audit de publication](docs/PUBLICATION_AUDIT.md), qui contient aussi la stratégie de mise en ligne.
