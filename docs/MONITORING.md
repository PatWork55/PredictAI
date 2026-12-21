# Monitoring et observabilité

## Architecture

Le profil Compose `monitoring` ajoute deux services facultatifs au démonstrateur :

- **Prometheus** collecte toutes les 15 secondes les métriques exposées par FastAPI sur `api:8000/metrics`, évalue les alertes et garde 15 jours d’historique par défaut.
- **Grafana** lit Prometheus et charge automatiquement le tableau PredictAI depuis les fichiers versionnés. Le tableau est en lecture seule afin que sa configuration reste reproductible.

FastAPI utilise `prometheus-client`. Ses métriques de processus viennent du collecteur Python fourni par cette bibliothèque. La durée HTTP va jusqu’à l’envoi complet de la réponse ASGI. La durée MLP est mesurée séparément autour de la propagation avant PyTorch, sans inclure le transport HTTP ou la standardisation.

Les compteurs ont des labels bornés (`method`, modèle de route, code HTTP ou résultat). Aucun identifiant moteur, cycle, nom de capteur ou mesure brute n’est exposé. Les appels du collecteur à `/metrics` ne sont pas comptés comme du trafic applicatif.

## Démarrer et consulter

Depuis la racine du dépôt, avec Docker Engine et Compose V2 :

```bash
docker compose config --quiet
docker compose --profile monitoring up -d --build --wait
bash scripts/check_monitoring.sh
```

- Prometheus : [http://127.0.0.1:9090](http://127.0.0.1:9090)
- Grafana : [http://127.0.0.1:3000](http://127.0.0.1:3000)
- API métriques : [http://127.0.0.1:8000/metrics](http://127.0.0.1:8000/metrics)

Le tableau « PredictAI · Supervision opérationnelle » est provisionné automatiquement. Sans configuration locale, le compte de démonstration est `admin` / `admin`, et les ports sont liés à `127.0.0.1`. Ce défaut ne doit servir qu’à une démonstration locale. Pour changer le mot de passe, définir `PREDICTAI_GRAFANA_ADMIN_PASSWORD` dans `.env` ; aucun secret privé n’est versionné.

Pour examiner les logs puis arrêter les services sans supprimer les volumes :

```bash
docker compose --profile monitoring logs --tail=100
docker compose --profile monitoring ps
docker compose --profile monitoring down
```

Les historiques Prometheus et la base Grafana persistent dans `prometheus_storage` et `grafana_storage`. La rétention Prometheus se configure par `PREDICTAI_PROMETHEUS_RETENTION` (15 jours par défaut). Les ports sont réglables avec `PREDICTAI_PROMETHEUS_PORT` et `PREDICTAI_GRAFANA_PORT`.

Les images sont figées sur Prometheus **v3.17.0** et Grafana OSS **13.4.0**, des versions stables publiées par leurs projets respectifs ([Prometheus](https://prometheus.io/download/), [Grafana](https://grafana.com/grafana/download?edition=oss&platform=docker)).

## Métriques exposées

| Métrique | Type / unité | Interprétation |
| --- | --- | --- |
| `predictai_http_requests_total` | Compteur, requêtes | Requêtes HTTP par méthode, route et code de réponse. |
| `predictai_http_request_duration_seconds` | Histogramme, secondes | Durée totale d’une requête HTTP ; ses buckets permettent d’estimer P50, P95 et P99. |
| `predictai_predictions_total` | Compteur, prédictions | Appels `/predict` terminés en succès HTTP ou en erreur HTTP. Une réponse valide n’est pas une preuve de justesse scientifique. |
| `predictai_model_inference_duration_seconds` | Histogramme, secondes | Temps du `forward` PyTorch du MLP uniquement. |
| `predictai_api_model_ready` | Jauge, 0 ou 1 | Indique si l’artefact du modèle est chargé dans le processus. |
| `up{job="predictai-api"}` | Jauge Prometheus, 0 ou 1 | Succès ou échec du dernier scrape de l’API ; c’est le signal de disponibilité opérationnelle. |
| `process_cpu_seconds_total` | Compteur, secondes CPU | Temps CPU cumulé du processus API ; sa dérivée estime le nombre de cœurs occupés. |
| `process_resident_memory_bytes` | Jauge, octets | Mémoire résidente RSS du processus Python FastAPI. |

Les percentiles d’histogramme sont des estimations agrégées par Prometheus, et non des percentiles exacts conservés requête par requête. Le coût total HTTP et le `forward` ne couvrent donc pas exactement les mêmes étapes.

## PromQL en pratique

PromQL est le langage de requête de séries temporelles de Prometheus. Une série est une valeur horodatée identifiée par son nom et ses labels.

```promql
sum by (status) (rate(predictai_http_requests_total[5m]))
```

Cette expression estime le nombre de requêtes par seconde sur les cinq dernières minutes et sépare les codes HTTP. Pour le P95 de latence HTTP :

```promql
histogram_quantile(
  0.95,
  sum by (le) (rate(predictai_http_request_duration_seconds_bucket[5m]))
)
```

`rate` transforme un compteur cumulatif en taux par seconde ; `sum by` agrège les séries en préservant les labels indiqués ; `histogram_quantile` estime un percentile depuis les buckets `le`.

## Alertes opérationnelles

Les règles sont dans `monitoring/prometheus/alerts.yml` et contrôlées par `promtool` dans `scripts/check_monitoring.sh` :

- **API ou MLP indisponible**. L’alerte se déclenche après une minute d’échec de la collecte (`up{job="predictai-api"} == 0`) ou d’indisponibilité du MLP (`predictai_api_model_ready == 0`). Elle couvre le cas où Prometheus accède toujours à `/metrics` alors que le modèle n’est pas chargé.
- **Erreurs HTTP élevées**. La part des réponses 5xx, calculée sur une fenêtre glissante de cinq minutes, dépasse 5 % pendant cinq minutes. La règle applique un plancher de 0,001 requête par seconde au dénominateur.
- **Latence P95 élevée**. Le P95 des requêtes HTTP mesurées, estimé sur une fenêtre glissante de cinq minutes, dépasse deux secondes pendant cinq minutes.

Ces seuils sont des valeurs opérationnelles de démonstration, ajustables dans le fichier de règles. Ils ne sont pas des seuils aéronautiques ni des critères de maintenance.

Prometheus évalue ces règles et les expose dans son interface. Aucun Alertmanager, courriel, SMS ou destinataire externe n’est configuré dans ce démonstrateur.

## Générer du trafic d’exemple

Pour remplir les courbes sans attendre du trafic d’interface, le script facultatif envoie des fenêtres observées du jeu NASA FD001 à l’API locale :

```bash
python scripts/generate_monitoring_traffic.py --requests 20 --delay 0.1
```

Le script affiche explicitement que ce trafic est simulé à partir de données enregistrées. Il ne transmet pas les vraies cibles RUL, ne calcule pas de métrique scientifique et refuse une URL d’API non locale. Ce trafic sert uniquement à observer les composants techniques.

## Monitoring opérationnel et suivi scientifique

Le dashboard Grafana observe la disponibilité, les volumes, les réponses HTTP, les latences et les ressources du processus. Il ne mesure pas la qualité du modèle.

- **Performance prédictive** : MAE, RMSE, R² ou score NASA nécessitent une RUL vraie alignée sur chaque prédiction. En usage, l’API reçoit uniquement les mesures des 30 cycles observés et aucun label RUL. Pour les données NASA de test, la cible est une RUL finale par moteur ; elle ne constitue pas un label continuellement disponible à chaque requête. Aucune précision « temps réel » n’est donc produite ici.
- **Data drift** : une évolution des distributions d’entrée doit être comparée à une référence représentative. PredictAI n’enregistre pas les valeurs de capteurs dans Prometheus et ne calcule donc pas de dérive dans cette phase. Le choix réduit la cardinalité et évite de placer des données brutes dans les séries temporelles.
- **Concept drift** : une évolution de la relation entre les capteurs et la RUL ne peut être quantifiée qu’après réception de cibles fiables ou d’un protocole d’étiquetage différé. Ces données ne sont pas disponibles dans le service actuel.

Les fenêtres historiques peuvent servir à un examen hors ligne documenté, avec les limites du dataset et sans confondre monitoring de service et validation scientifique. Elles ne sont pas injectées comme « vérité terrain » dans Grafana.

## Vérification

Le contrôle local vérifie le format de métriques, la configuration et les règles avec `promtool`, la cible active Prometheus, l’endpoint de santé Grafana, sa source de données et le dashboard provisionné :

```bash
docker compose --profile monitoring up -d --build --wait
bash scripts/check_monitoring.sh
docker compose --profile monitoring logs --tail=100
docker compose --profile monitoring down
```

Le workflow Docker exécute ce contrôle après le test HTTP du démonstrateur. Il ne publie pas les images. Sans accès au daemon Docker, seul le parsing statique des fichiers de configuration est possible ; il ne valide ni les images ni la collecte réelle.
