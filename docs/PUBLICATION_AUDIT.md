# Audit avant la première publication

## Périmètre du dépôt privé

Le dépôt privé comprend le code, les tests, les configurations, la documentation, l’instantané FD001 sélectionné par `.gitignore`, les illustrations autorisées pour cet usage et les notebooks pédagogiques sans sorties ni données intégrées. Les originaux exécutés sont conservés dans `notebooks/.executed/`, ignoré par Git. Ils peuvent afficher des extraits de données ou des graphiques dérivés.

Les données brutes, les archives, les fichiers de configuration secrets, les environnements Python, les rapports locaux, les états MLflow et les ressources visuelles facultatives obtenues séparément sont exclus. Les 12 fichiers scientifiques d’origine sont récupérés directement auprès de la NASA ou importés depuis une archive locale, puis vérifiés par empreinte. Les 24 fichiers scientifiques figés contrôlés par la CI permettent de reprendre le démonstrateur sans entraînement.

Le fichier le plus volumineux est le CSV des prédictions classiques, à 1,48 Mio. Le contrôle par motifs a porté sur les textes et les sorties textuelles des notebooks. Il n’a relevé aucun jeton connu, clé privée ou chemin personnel. Ce contrôle ne couvre pas les éléments visibles dans les images encodées. L’adresse de l’auteur du commit sera inscrite dans les métadonnées Git.

Le périmètre de la MIT figure dans les [avis de tiers](../THIRD_PARTY_NOTICES.md). La NASA fournit l’archive et sa citation de référence, tandis que les conditions de republication des données et de leurs dérivés restent à confirmer. La figure C-MAPSS dispose de sa propre notice NTRS. Vérifier également l’origine et les conditions des sept WebP et le périmètre des droits MIT. [Source NASA](https://www.nasa.gov/ames/intelligent-systems/pcoe/datasets/#6-turbofan-engine-degradation-simulation) · [Notice NTRS](https://ntrs.nasa.gov/citations/20090029214) · [Audit C-MAPSS](CMAPSS_REUSE.md)

## Fichiers requis au démarrage

Les chemins ci-dessous sont relatifs à la racine. Le dépôt livrerait les artefacts compilés par les phases précédentes. Les données brutes se récupèrent séparément depuis l’archive officielle.

| Fonction | Fichiers |
| --- | --- |
| Poids et architecture de l’inférence | src/models/mlp.py, artifacts/fd001_mlp/model_state.pt |
| Standardisation et ordre des capteurs | artifacts/fd001_preprocessing/scaler.joblib et manifest.json |
| Conversion inverse de la RUL | artifacts/fd001_mlp/config.json, entrée target_scaling |
| Métadonnées de performance de l’API | artifacts/fd001_final_evaluation/metrics.csv |
| Simulation et affichage des références | data/raw/test_FD001.txt, data/raw/RUL_FD001.txt, manifeste, dashboard/assets/sensors.csv |
| Comparaison et indicateurs du dashboard | artifacts/fd001_final_evaluation/metrics.csv et evaluation.json, artifacts/fd001_baselines/metrics.csv, config.json des dossiers fd001_mlp, fd001_lstm, fd001_gru et fd001_transformer, schémas de dashboard/assets/diagrams |
| Explicabilité du dashboard | artifacts/fd001_final_evaluation/permutation_importance.csv et integrated_gradients.npz, référentiel des capteurs et visuels locaux |

Les poids des autres réseaux, les modèles Joblib classiques, les artefacts de prétraitement hors scaler et manifeste et les historiques restent utiles à la reproduction et à la suite de tests. Ils ne sont pas requis pour servir une prédiction Web. La récupération primaire est le clonage de l’instantané validé. Si la redistribution publique de tout ou partie de l’instantané est refusée, retirer les fichiers concernés du périmètre Git et fournir une archive autorisée avec des empreintes SHA-256. Aucun emplacement distant n’est disponible pour cette variante aujourd’hui.

## Déploiement de démonstration

Utiliser une seule machine Linux x86-64 déjà disponible, avec les deux images Compose existantes. Sur l’hôte, cloner le dépôt privé, préparer le jeu NASA depuis sa source officielle et démarrer les deux services sans profil facultatif.

```bash
bash scripts/prepare_data.sh
docker compose up -d --build --wait api dashboard
bash scripts/check_compose.sh
```

Conserver les ports hôte sur la boucle locale et utiliser le point d’entrée HTTPS déjà disponible sur l’hôte ou auprès de l’hébergeur. Publier Streamlit à la racine d’une adresse dédiée avec prise en charge des WebSockets. Si l’API doit être accessible aux recruteurs, publier FastAPI via une deuxième adresse HTTPS et appliquer les limites de requêtes déjà disponibles sur ce point d’entrée. Streamlit continue à joindre FastAPI à `http://api:8000`. Aucun des profils MLflow, Prometheus ou Grafana n’est nécessaire sur l’hôte de démonstration.

Valider le trajet complet dans un navigateur et via `/health`, ainsi que la prédiction de référence, avant de partager les liens. Vérifier les droits des données et visuels affichés avant toute mise en ligne. En l’absence d’hôte ou de point d’entrée HTTPS déjà disponible, conserver la démonstration locale. Toute souscription payante requiert l’accord du propriétaire.

## Passage en public et release

1. Vérifier la réussite des trois workflows sur le même commit. Le premier push sur `master` ou `main` lance les workflows existants.
2. Préparer `v1.0.0` en brouillon sur ce commit avec les [notes de version](RELEASE_V1.0.0.md). L’archive GitHub de la release est issue de l’arbre du tag.
3. Avant de rendre le dépôt public, valider les droits du code, des visuels, des fichiers dérivés FD001 et des sorties de notebooks présents dans tout l’historique. Si des fichiers doivent rester privés, préparer un historique public distinct qui les exclut. Documenter la récupération de tout instantané séparé autorisé avant d’annoncer un démarrage reproductible à partir du dépôt public.

[Gestion d’une release GitHub](https://docs.github.com/fr/repositories/releasing-projects-on-github/managing-releases-in-a-repository)
