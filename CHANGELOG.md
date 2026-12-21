# Historique

## Phase 10.5 — Monitoring opérationnel

- Ajout de métriques Prometheus à faible cardinalité pour les requêtes HTTP, prédictions, durée totale, temps de propagation avant du MLP et disponibilité du modèle.
- Ajout des profils Docker Compose optionnels Prometheus/Grafana, des alertes de disponibilité, d’erreurs HTTP et de latence, ainsi que d’un tableau Grafana provisionné en français.
- Ajout de tests de métriques et de configuration, d’un script de vérification du monitoring et d’un générateur facultatif de trafic simulé depuis FD001.
- Le monitoring décrit le fonctionnement technique seulement ; aucune précision en temps réel ni dérive scientifique n’est fabriquée.

## Non publié

- Préparation du dépôt public avec documentation, périmètre de licence, dépendances par usage et instantané FD001 récupérable sans entraînement.
- Configuration des chemins de données et d’artefacts, de l’adresse de l’API et des serveurs locaux. Barre d’outils Streamlit en mode lecteur.

## Console 1.2.0

- Console responsive, rejeu de moteurs, comparaison de neuf configurations et explicabilité du MLP.
- Intégration de sept illustrations locales générées par IA et maintien de la coupe scientifique NASA.

## Conteneurisation locale (non publiée)

- Services Docker distincts pour le MLP sur CPU et la console Streamlit.
- Préparation C-MAPSS hors démarrage, validation des SHA-256 et montages d’exécution en lecture seule.

## Cycle de vie des modèles (non publié)

- Profil MLflow optionnel avec SQLite, import rétrospectif des neuf configurations et paquet PyFunc du MLP figé.
