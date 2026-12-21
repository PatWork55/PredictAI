# C-MAPSS — provenance et redistribution

| Source examinée | Constat |
| --- | --- |
| [NASA Open Data](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) | Accès public au ZIP C-MAPSS. Le champ de licence est non renseigné. |
| [NASA Ames PCoE, jeu nº 6](https://www.nasa.gov/ames/intelligent-systems/pcoe/datasets/#6-turbofan-engine-degradation-simulation) | Le PCoE identifie les quatre sous-ensembles, fournit le ZIP officiel et demande de citer Saxena et Goebel (2008). La notice consultée ne donne pas de licence de redistribution pour le jeu nº 6. |
| [Zenodo, DOI 10.5281/zenodo.15346912](https://doi.org/10.5281/zenodo.15346912) | Le DOI est cité comme source C-MAPSS dans un [article indexé](https://www.mdpi.com/2076-3417/16/23/11975). La notice primaire est inaccessible depuis l’environnement de vérification. |
| [API Zenodo](https://zenodo.org/api/records/15346912) et [API DataCite](https://api.datacite.org/dois/10.5281/zenodo.15346912) | La lecture des métadonnées de droits a échoué. Une [source secondaire](https://github.com/haqnawaz82/Predictive-Maintenance-AI) annonce CC BY 4.0, sans établir le titulaire des droits, la portée de cette licence ou l’identité des quatre sous-ensembles et du ZIP officiel. |
| Documentation dans le ZIP de référence | Le README original décrit les fichiers, le protocole et la citation. Aucune licence n’y a été relevée. La [notice NTRS](https://ntrs.nasa.gov/citations/20090029214) autorise l’usage public de l’article associé. Cette indication porte sur l’article. |

L’absence de licence renseignée ne constitue pas une interdiction. Les éléments accessibles ne suffisent cependant pas à confirmer l’autorisation de republier les quatre sous-ensembles originaux. La stratégie actuelle récupère le ZIP directement auprès de la NASA, sans intermédiaire. Les données existantes sont conservées et les données brutes restent hors Git et hors images Docker.

Le script essaie la source PCoE puis le lien d’archive du portail NASA Open Data. Le manifeste versionné contient l’empreinte du ZIP de référence local et celles de ses fichiers. Le script calcule et consigne le SHA-256 de chaque archive effectivement importée et vérifie indépendamment les 12 fichiers scientifiques des quatre sous-ensembles contre le manifeste versionné. Un réemballage du ZIP est admissible si les fichiers scientifiques correspondent octet pour octet. La provenance locale conserve aussi les empreintes des documents importés. Les sources et le contrôle sont identiques pour un téléchargement et un ZIP local.

Pour reconsidérer l’inclusion dans un dépôt public, vérifier le déposant, la portée des droits, les fichiers et leurs empreintes au moyen des notices primaires et, si nécessaire, confirmer l’autorisation auprès du PCoE. La redistribution de l’instantané dérivé et des visuels tiers reste distincte. [Avis de tiers](../THIRD_PARTY_NOTICES.md)
