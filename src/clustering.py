from dataclasses import dataclass
import os
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans as SKKMeans
from sklearn.mixture import GaussianMixture
from typing import Optional, Tuple
from src.utils import denormalize_features, format_celltext
import xarray as xr


class Model:
    pass


@dataclass
class Clustering:
    ds_train: xr.Dataset
    n_clusters: int
    random_state: int = 7
    name = "generic"

    def __post_init__(self):
        self.x, self.y, self.lon, self.lat = self.get_coords()
        self.model = self.model_init()

    def model_init(self) -> Model:
        raise NotImplementedError

    def fit(self) -> None:
        feat = self.ds_train["features"].transpose("y", "x", "feature")
        self.land_mask = self.ds_train["land_mask"].values
        points = feat.values[self.land_mask, :]
        self.model.fit(points)

    def predict(self, ds: xr.Dataset) -> xr.Dataset:
        """
        ! Attention !: ds doit avoir la même grille que self.ds_train
        """
        feat = ds["features"].transpose("y", "x", "feature")
        points = feat.values[self.land_mask, :]
        labels_land = self.model.predict(points)
        labels = np.full(self.land_mask.shape, fill_value=-1, dtype=int)  # valeur en mer = -1
        labels[self.land_mask] = labels_land

        ret = xr.DataArray(
            labels,
            coords={"y": ds["y"], "x": ds["x"]},
            dims=("y", "x"),
            name="cluster_id",
        )

        return ds.assign(cluster_id=ret)
    
    def get_coords(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ds = self.ds_train
        x2d, y2d = np.meshgrid(ds["x"].values, ds["y"].values, indexing="xy")
        return x2d, y2d, ds["lon"].values, ds["lat"].values

    def visualize(self, ds: xr.Dataset, save_f: Optional[str] = None):
        clusters = ds["cluster_id"].values.ravel()
        lon = ds["lon"].values.ravel()
        lat = ds["lat"].values.ravel()

        plt.figure(figsize=(7, 8))
        cmap = plt.get_cmap("Dark2", self.n_clusters + 1)
        sc = plt.scatter(lon, lat, c=clusters, cmap=cmap, s=4, marker="s")

        plt.xlabel("Longitude")
        plt.ylabel("Latitude")

        patches = [
            mpatches.Patch(color=cmap(i), label=f"cluster {i - 1}")
            for i in range(self.n_clusters + 1)
        ]
        plt.legend(handles=patches, title="Clusters", bbox_to_anchor=(1.05, 1.0))

        if save_f is not None:
            dir_name = f"fig_{self.name}"
            os.makedirs(dir_name, exist_ok=True)
            save_path = os.path.join(dir_name, save_f)
            plt.savefig(save_path)
            
        plt.show()

    def get_centroids(
            self, 
            ds: xr.Dataset, 
            nrm: Optional[dict] = None, 
            save_viz: Optional[str] = None
        ) -> dict[int, xr.DataArray]:
        """
        On associe un cluster à son centroïde, défini comme les moyennes des features moyennées
        sur 12 mois
        """

        if nrm:
            ds = denormalize_features(ds, nrm["mean"], nrm["std"])

        features, labels = ds["features"], ds["cluster_id"]
        feat_names = features["feature"].values.astype(str)
        base_vars = [n.split("_month_")[0] for n in feat_names]
        var_list = sorted(set(base_vars))

        var_to_idx = {}
        for i, v in enumerate(base_vars):
            var_to_idx.setdefault(v, []).append(i)

        centroids: dict[int, xr.DataArray] = {}
        rows, cluster_ids = [], []

        for cid in np.unique(labels.values):
            cid = int(cid)
            if cid < 0: continue

            mask = (labels == cid)
            feat_c = features.where(mask, drop=True)
            centroid_full = feat_c.mean(dim=("y", "x"), skipna=True)

            vals = []
            for v in var_list:
                idx = var_to_idx[v]
                vals.append(float(centroid_full.isel(feature=idx).mean().values))

            centroid_da = xr.DataArray(np.array(vals), coords={"var": var_list}, dims=("var",), name=f"centroid_{cid}")
            centroids[cid] = centroid_da
            rows.append(vals)
            cluster_ids.append(cid)

        if save_viz and rows:
            C = np.array(rows)
            fig, ax = plt.subplots(
                figsize=(
                    max(4, len(var_list) * 1.2), 
                    max(3, len(cluster_ids) * 0.5)
                )
            )
            table = ax.table(
                cellText=[[format_celltext(v) for v in row] for row in C],
                rowLabels=cluster_ids,
                colLabels=var_list,
                loc="center",
            )
            table.auto_set_font_size(False)
            table.set_fontsize(8)
            table.scale(1.2, 1.2)
            ax.axis("off")
            ax.set_title(f"Cluster centroids ({self.name})")

            dir_name = f"fig_{self.name}"
            os.makedirs(dir_name, exist_ok=True)
            save_path = os.path.join(dir_name, save_viz)
            plt.savefig(save_path, bbox_inches="tight")
            plt.show()

        return centroids


@dataclass
class KMeans(Clustering):
    name = "k-means"

    def model_init(self) -> SKKMeans:
        return SKKMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            n_init="auto",
        )
    
@dataclass
class GMM(Clustering):
    name = "gmm"

    def model_init(self) -> GaussianMixture:
        return GaussianMixture(
            n_components=self.n_clusters,
            random_state=self.random_state
        )
    