# Intégration continue de PredictAI

## Organisation des workflows

Les workflows se trouvent dans `.github/workflows/` et utilisent Python 3.12 sur les runners Ubuntu hébergés par GitHub.

| Workflow | Contrôles |
| --- | --- |
| `quality-tests.yml` | Ruff, syntaxe Python, formatage, YAML/TOML, `pip check`, PyTorch CPU, récupération et validation C-MAPSS, empreintes des 24 entrées figées, suite de tests complète, JUnit et couverture. |
| `docker-validation.yml` | Configuration Compose, construction locale des images applicatives avec cache BuildKit, données validées, démarrage du profil monitoring avec healthchecks, appel HTTP par DNS interne, prédiction FD001 de référence, scrape de Prometheus, règles et dashboard Grafana. |
| `mlflow-integration.yml` | Profil optionnel MLflow, healthcheck, import rétrospectif exécuté deux fois et vérification de neuf runs, d'une version de registre et de l'alias de déploiement. |

Chaque workflow s'exécute sur un push ou une pull request visant `main` ou `master` (la branche locale actuelle est `master`), et peut être lancé manuellement (`workflow_dispatch`). Les exécutions précédentes sur la même branche sont annulées quand un nouveau commit les remplace. Les permissions `GITHUB_TOKEN` sont limitées à `contents: read` et `checkout` ne conserve pas le jeton dans la configuration Git. Aucun workflow ne déploie, ne pousse d'image et ne nécessite de secret.

Les actions sont référencées sur des versions stables explicites : `actions/checkout@v7.0.1`, `actions/setup-python@v7.1.0`, `actions/upload-artifact@v7.0.2`, `docker/setup-buildx-action@v4.4.1` et `docker/build-push-action@v7.4.0`. Elles utilisent les runtimes actuels des runners Ubuntu GitHub.

Les workflows de validation Docker et MLflow ont des délais plus longs car ils construisent des images et téléchargent les données depuis leur source de référence. L'archive NASA, les poids et les résultats ne sont pas placés dans un cache partagé ou dans les images. Les caches pip ne contiennent que les paquets Python ; le cache BuildKit ne contient que les couches produites par les Dockerfiles, qui n'intègrent ni données brutes ni artefacts de modèle.

## Exécution locale des contrôles

Préparer Python 3.12 et l'environnement CPU isolé :

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-ci.txt
python -m pip check
```

Vérifier la syntaxe, les imports, le style, les données et les empreintes :

```bash
python -m compileall -q api dashboard mlops scripts src tests
ruff check api dashboard mlops scripts src tests
ruff format --check api dashboard mlops scripts src tests
python scripts/download_data.py
python scripts/validate_data.py
python scripts/verify_science.py
mkdir -p reports
python -m pytest -q --strict-config --strict-markers \
  --junitxml=reports/junit.xml \
  --cov=api --cov=dashboard --cov=mlops --cov=src \
  --cov-report=term-missing --cov-report=xml:reports/coverage.xml
```

Le téléchargement est réutilisé si l'archive et les fichiers présents passent les contrôles du manifeste et les empreintes de référence. En CI, les fichiers de données restent temporaires sur le runner ; ils ne sont ni téléversés comme rapports ni conservés dans le cache.

Pour reproduire le test de conteneurs sur une machine Docker :

```bash
docker compose config --quiet
docker info
docker compose build
bash scripts/prepare_data.sh
docker compose up -d --no-build --wait
bash scripts/check_compose.sh
docker compose logs --tail=100
docker compose down --remove-orphans
```

Pour le contrôle du service MLflow :

```bash
docker compose --profile mlops config --quiet
docker compose --profile mlops up -d --build --wait mlflow
MLFLOW_TRACKING_URI=http://127.0.0.1:5000 \
MLFLOW_REGISTRY_URI=http://127.0.0.1:5000 \
python scripts/import_mlflow.py
MLFLOW_TRACKING_URI=http://127.0.0.1:5000 \
MLFLOW_REGISTRY_URI=http://127.0.0.1:5000 \
python scripts/import_mlflow.py
docker compose --profile mlops down --remove-orphans
```

Les tests d'intégration MLflow de la suite utilisent un serveur SQLite temporaire réel et sont exécutés avec les autres tests. Le workflow dédié complète ce contrôle en validant le conteneur MLflow et l'import via HTTP. Aucun modèle n'est réentraîné.

## Vocabulaire

- **GitHub Actions** est le service d'automatisation qui exécute des contrôles à chaque changement de code.
- Un **workflow** est un fichier YAML décrivant une chaîne d'automatisation, ses événements et ses tâches.
- Un **job** regroupe des étapes qui s'exécutent sur un même runner ; des jobs différents peuvent fonctionner en parallèle.
- Une **step** est une action ou une commande d'un job.
- Un **runner** est la machine temporaire sur laquelle le job s'exécute. PredictAI utilise Ubuntu et installe Python 3.12.
- Un **trigger** (déclencheur) est l'événement qui lance le workflow : push, pull request ou demande manuelle ici.
- Le **cache** conserve des dépendances autorisées ou des couches de construction pour éviter de les télécharger ou reconstruire à chaque passage. Ce n'est pas un stockage de données projet : les données NASA et artefacts scientifiques en sont exclus.
- Un **artefact de CI** est un fichier produit par un job et conservé pour inspection. PredictAI conserve brièvement le rapport JUnit et le rapport de couverture ; aucun jeu de données ni modèle n'est joint.
- L'**intégration continue (CI)** exécute régulièrement des vérifications reproductibles sur les changements proposés.
- Le **déploiement continu (CD)** mettrait une version sur un environnement cible après les validations. Cette étape n'est pas configurée : aucun déploiement distant n'est déclenché.

## Limites de validation

Une exécution locale peut valider les tests Python et Docker si toutes les dépendances, les données et un démon Docker utilisable sont disponibles. La validation de la configuration d'un workflow ne remplace pas son exécution réelle sur un runner GitHub. Les badges de réussite ne seront ajoutés qu'après création du dépôt distant et première exécution réelle.
