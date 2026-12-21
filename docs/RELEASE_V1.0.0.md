## PredictAI v1.0.0

- Démonstrateur de maintenance prédictive sur les trajectoires simulées NASA C-MAPSS FD001, avec rejeu moteur et comparaison de neuf configurations.
- Prédiction de la durée de vie restante sur 30 cycles observés. Le MLP figé est servi sur CPU par FastAPI et Streamlit.
- Sur les 100 moteurs du test FD001, le MLP obtient une MAE de **16,63 cycles**, une RMSE de **21,50 cycles** et un score NASA de **2 349,66**.
- Démarrage avec Docker Compose, contrôle de 24 empreintes scientifiques et profils locaux facultatifs pour MLflow, Prometheus et Grafana.

Consulter le README pour le démarrage et le périmètre des droits. Les données brutes C-MAPSS se récupèrent séparément depuis leur source officielle. Cette version est destinée à la démonstration sur données simulées.
