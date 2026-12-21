# Crédits visuels PredictAI

## Visuels fournis localement

- **Coupe fonctionnelle C-MAPSS** — `images/cmapss-engine.jpg`, figure 1 de *Damage Propagation Modeling for Aircraft Engine Prognostics* (Saxena, Goebel, Simon et Eklund, PHM 2008). Image JPEG extraite sans retouche du PDF livré avec FD001. Le catalogue NTRS indique « Public Use Permitted ». Cette coupe est utilisée dans la maintenance, l’explicabilité et comme visuel de repli dans la bannière. [Notice NTRS et autorisation d’utilisation](https://ntrs.nasa.gov/citations/20090029214)
- **Logo et schémas de réseaux** — visuels originaux PredictAI, destinés à ce démonstrateur. Les schémas illustrent les architectures réellement définies dans `src/models/`. La figure C-MAPSS reste distincte de ces schémas.

## Originaux vérifiés à télécharger manuellement

Le téléchargement depuis Wikimedia est bloqué dans l’environnement de développement. Enregistrer chaque original depuis le lien « Original file » sous le nom ci-dessous dans `dashboard/assets/images/`. Pour les JPEG de grande taille, une version redimensionnée à 1 400 pixels sur le plus grand côté suffit. Ces fichiers restent locaux. Leur absence déclenche un repli vers la coupe C-MAPSS ou un lien documentaire, sans téléchargement automatique.

| Fichier local | Sujet et crédit | Licence et fiche originale |
|---|---|---|
| `turbofan-hero.jpg` | Photo d’un turboréacteur GE au National Air and Space Museum, Atomicdragon136. Un filtre bleu est appliqué à l’affichage. | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Fichier GE turbofan.jpg](https://commons.wikimedia.org/wiki/File:GE_turbofan.jpg) |
| `thermocouple.jpg` | Thermocouple de type K, Harke. Exemple de capteur générique. | Domaine public déclaré par l’auteur · [Fichier Thermocouple K (2).jpg](https://commons.wikimedia.org/wiki/File:Thermocouple_K_(2).jpg) |
| `compressor.jpg` | Rotor axial de compresseur au Deutsches Museum, Wilfredo Rodríguez. | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) · [Fichier Turbine rotor, Deutsches Museum.jpg](https://commons.wikimedia.org/wiki/File:Turbine_rotor,_Deutsches_Museum.jpg) |
| `turbine-blade.svg` | Aube de turbine haute pression avec refroidissement interne, Tomeasy. | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) · [Fichier GaTurbineBlade.svg](https://commons.wikimedia.org/wiki/File:GaTurbineBlade.svg) |

Les images complémentaires illustrent des familles de composants et de mesures. Les documents FD001 ne spécifient pas de modèle de sonde physique ni de coordonnées de montage.

## Référentiel des mesures

`sensors.csv` traduit les descriptions et unités du tableau 2 du rapport NASA. La numérotation des colonnes est confirmée par le tableau 2 de l’étude ci-dessous. Les zones de l’interface regroupent les mesures par composant ou famille fonctionnelle. Une cellule vide indique qu’une position ou un composant exact n’est pas établi. Le tableau NASA ne donne pas d’unité exploitable pour `htBleed`. [Rapport NASA, tableau 2](https://ntrs.nasa.gov/api/citations/20090029214/downloads/20090029214.pdf#page=3) · [Étude FD001, tableau 2 et numérotation](https://www.mdpi.com/2075-1702/10/7/552)

## Emplacements WebP pour les prochains visuels

| Fichier facultatif | Affichage | Repli |
|---|---|---|
| `engine_hero.webp` | Photo de la bannière | JPEG du turboréacteur, coupe C-MAPSS, puis fond bleu nuit uniforme |
| `engine_cutaway.webp` | Grande illustration de la console de maintenance | Coupe NASA dans la section pédagogique |
| `temperature_sensor.webp` | Capteur de température | Thermocouple crédité ou fiche source |
| `pressure_sensor.webp` | Capteur de pression | [Catégorie Wikimedia des capteurs de pression](https://commons.wikimedia.org/wiki/Category:Pressure_sensors) |
| `turbine.webp` | Turbine | Illustration d’aube créditée ou fiche source |
| `compressor.webp` | Compresseur | Photo du rotor créditée ou fiche source |

Ces chemins sont prêts pour des fichiers locaux. Ajouter l’auteur, la source et la licence à ce document lors de l’intégration de chaque nouvel original.

Le fichier facultatif `fan.webp` illustre une soufflante de turboréacteur. Les sept fichiers WebP sont des visuels d’ambiance fournis séparément. La coupe C-MAPSS demeure la référence scientifique et aucun téléchargement automatique n’est effectué.

### Illustrations fournies pour la console

Les sept WebP sont des illustrations générées par IA fournies pour PredictAI. Elles illustrent une catégorie de composant ou de mesure. Pour situer les fonctions documentées du moteur, consulter la coupe scientifique NASA dans sa section dédiée.
