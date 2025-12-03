## Hackathon MeteoFrance 2025 - Défi 5

* **Sujet** : "Utiliser l’intelligence artificielle pour extraire des informations pertinentes des nouvelles données de projections climatiques"
* **Participants** : Arthur MELLINGER, Henri UPTON
* **Date** : Décembre 2025

### 1. Usage 

#### 1.1. Installation des dépendances

Récupérer les dépendances à l'aide du package *uv* de gestion des dépendances : 

```bash
pip install uv
uv --version
```

#### 1.2. Prise en main des modèles

Un [notebook d'exemple](./main.ipynb) permet de prendre en main les méthodes développées dans le cadre de ce hackathon pour un jeu de données d'exemple localisé dans le [dossier "data_processed"](./data_processed/). Tous les scripts et utilitaires développés sont disponibles [dans le dossier source "src"](./src/). 

```python
from src.load_data import *
from src.clustering import *
ds_hist, ds_ssp = load(mode="yearly-cycle")

km = KMeans(ds_train=ds_hist, n_clusters=4, random_state=7)
km.fit()

clusters_hist = km.predict(ds_hist)
clusters_ssp  = km.predict(ds_ssp)

km.visualize(clusters_hist, save_f="clusters_hist.png")
km.visualize(clusters_ssp, save_f="clusters_ssp.png")
```

### 2. Développements et Résultats

#### 2.1. Données utilisées 



#### 2.2. Méthodes de clustering

TBU

#### 2.3. Graphiques obtenus

*Clistering obtenu pour les données historical*
![image_historical](./fig_k-means/clusters_hist.png)

*Clistering obtenu pour les données ssp370*
![image_ssp370](./fig_k-means/clusters_ssp.png)

*valeurs des centroides par cluster*
![centroids](./fig_k-means/clusters_legend.png)


