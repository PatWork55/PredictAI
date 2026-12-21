# MLflow dans PredictAI

Une **expérience** regroupe des essais comparables. Un **run** enregistre un essai, avec ses paramètres, ses métriques et ses fichiers. Les paramètres décrivent la configuration utilisée. Les métriques mesurent le résultat et peuvent être suivies par étape, par exemple la perte après chaque époque. Les **artefacts** sont les fichiers conservés pour examiner ou reproduire le résultat, comme un graphique, un manifeste ou un checkpoint.

Le **Model Registry** fournit un nom et des versions à un modèle que l’on peut recharger. Un **alias** pointe vers une version, par exemple le candidat retenu pour un déploiement. Dans un projet professionnel, cette distinction permet d’auditer des mesures, de relier un résultat à ses fichiers et de promouvoir explicitement une version. L’entraînement ajuste des poids. L’enregistrement référence un modèle exécutable. Le déploiement décide quelle version traite les requêtes. [Guide MLflow du registre](https://mlflow.org/docs/latest/ml/model-registry/workflow/)

## Services

Depuis la racine du projet, après la préparation habituelle de FD001 :

~~~bash
docker compose up -d --wait
docker compose --profile mlops up -d --wait
docker compose --profile mlops ps
docker compose --profile mlops logs mlflow
~~~

Le premier démarrage lance FastAPI et Streamlit seuls. Le second active le serveur MLflow **3.18.2** sur [http://127.0.0.1:5000](http://127.0.0.1:5000). Il s’exécute sous l’UID non-root 10001, dans une image Python 3.12 slim. Le volume nommé **mlflow_storage** conserve la base SQLite et les artefacts derrière le serveur. Seul le port hôte de la boucle locale est publié. Les variables de **.env.example** règlent le port hôte, les hôtes HTTP autorisés et le niveau des logs. Aucun service applicatif ne dépend de MLflow. Ne pas exposer ce serveur de développement à Internet. Un arrêt Compose normal conserve le volume. [Architecture du serveur MLflow](https://mlflow.org/docs/latest/self-hosting/architecture/tracking-server/)

## Importer puis vérifier

Dans un environnement Python local disposant des dépendances de l’API et de PyTorch CPU, installer le client et lancer :

~~~bash
python -m pip install -r requirements-mlflow.txt
python -m scripts.import_mlflow --dry-run
python -m scripts.import_mlflow --tracking-uri http://127.0.0.1:5000
~~~

Le mode à blanc vérifie les empreintes des fichiers scientifiques et affiche les neuf charges sans contacter le serveur. **--import-only** enregistre les runs sans charger les fichiers bruts. Le mode complet nécessite **test_FD001.txt** dans le répertoire de données préparé, pour contrôler le modèle rechargé sur les 100 fenêtres officielles du MLP. Aucun fichier NASA brut n’est envoyé au serveur.

Dans l’interface, ouvrir l’expérience **PredictAI-FD001-Retrospective**. Ses neuf runs portent l’origine **retrospective**, puisque les essais initiaux ont été effectués hors MLflow. Les métriques ont pour préfixes **validation_exhaustive/**, **validation_truncated/** et **test_fd001_official/**. Les réseaux enregistrent aussi leurs courbes sous **epoch/**. Les fichiers incluent les graphiques disponibles, les checkpoints, les configurations et les empreintes. L’empreinte de la charge importée permet de reprendre un import interrompu et de réutiliser les runs terminés. Exécuter un import à la fois sur un même serveur.

Dans **Models**, consulter **PredictAI-RUL-MLP**. Le paquet PyFunc réutilise le même prédicteur et les mêmes artefacts que FastAPI. Sa signature prend **window_id**, **cycle** et les 15 capteurs bruts nommés. Chaque fenêtre contient 30 cycles entiers consécutifs dans l’ordre croissant. La sortie contient **window_id** et **rul_cycles**, une ligne par fenêtre. L’import vérifie les prédictions de la version rechargée avant l’attribution de l’alias **deployment-candidate**. Un alias existant vers une autre version reste en place. FastAPI continue à utiliser son instantané local.

## Futurs entraînements

Pour activer le suivi, exporter **MLFLOW_TRACKING_URI=http://127.0.0.1:5000** et, facultativement, **PREDICTAI_MLFLOW_EXPERIMENT**. Les scripts existants exportent d’abord leurs fichiers locaux, puis ouvrent un run par configuration et y consignent la configuration, les métriques, les séries par époque et les fichiers produits. Un échec de journalisation laisse les sorties locales disponibles. En l’absence de la variable, les scripts fonctionnent sans importer MLflow. Aucun des runs historiques n’est recréé par entraînement.

## Tests

~~~bash
python -m pytest -q
python -m pytest -q tests/test_mlops.py
python scripts/verify_science.py
~~~

Avec MLflow installé, le test d’intégration crée un backend SQLite temporaire et vérifie l’import répété, les artefacts, le rechargement et l’alias. Sur Ubuntu, répéter l’import contre le serveur Compose, vérifier que les identifiants sont réutilisés et contrôler l’état du service dans Compose.

### Reprendre un import arrêté sur un ancien paquet

Relancer la commande d’import complète avec le code à jour. Les neuf empreintes de runs historiques restent identiques. Le paquet exécutable est indexé séparément sous **model_packages/<empreinte>/** dans le run du MLP. Son identité couvre les fichiers Python embarqués, le générateur du paquet et l’instantané scientifique. Le dossier historique **model/** est conservé. Le paquet corrigé inclut une fenêtre d’exemple synthétique de 30 cycles construite à partir des moyennes du scaler. La version est réutilisée lors des reprises suivantes et l’alias est attribué après vérification des 100 prédictions.
