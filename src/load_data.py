import numpy as np
import os
from src.utils import *
from typing import Optional, Tuple
import xarray as xr


def get_data(data_dir: str, var_list: list[str]) -> xr.Dataset:
    """
    /!\ Le dataset de sortie est en projection Lambert
    """
    ds_list = []
    for var in var_list:
        var_dir = os.path.join(data_dir, f"{var}Adjust", "version-hackathon-102025")
        var_fp = os.path.join(var_dir, os.listdir(var_dir)[0])
        ds_var = xr.open_dataset(var_fp)
        ds_list.append(ds_var)

    ds_raw = xr.merge(ds_list, compat="override")  # diff de lat/lon < 1e-13
    return ds_raw


def process_data(
    ds: xr.Dataset, var_list: list[str], mode: str = "yearly-cycle"
) -> xr.Dataset:
    """
    Transforme les séries temporelles en un nombre processable de features
    Modes disponibles :
    - 'yearly-cycle' : pour chaque (loc, var), features = moyennes horaires + moyennes par mois
                   donc 36 * nvar features
    """
    if mode == "yearly-cycle":
        features_list = []
        feature_names = []

        for var in var_list:
            da = ds[f"{var}Adjust"]
            monthly_means = da.groupby("time.month").mean("time", skipna=True)
            features_list.append(monthly_means.values)
            feature_names.extend([f"{var}_month_{m}" for m in range(1, 13)])

        features = np.concatenate(features_list, axis=0)
        non_na_mask = np.isfinite(features).any(axis=0)

        ds_feat = xr.Dataset(
            {"features": (("feature", "y", "x"), features)},
            coords={
                "feature": feature_names,
                "y": ds["y"],
                "x": ds["x"],
                "lon": (("y", "x"), ds["lon"].values),
                "lat": (("y", "x"), ds["lat"].values),
            },
        )
        ds_feat["land_mask"] = (("y", "x"), non_na_mask)

        return ds_feat

    else:
        raise ValueError(f"Mode {mode} not implemented yet")


def load(
    raw_data_dir_dict: dict[str, str],
    processed_data_dir: str,
    var_list: list[str],
    mode: str = "yearly-cycle",
) -> Tuple[xr.Dataset, xr.Dataset]:
    ret = {}
    for k, dir in raw_data_dir_dict.items():
        vars_concat = "-".join(var_list)
        save_f = f"{k}_{mode}_{vars_concat}.nc"
        print(processed_data_dir)
        save_path = os.path.join(processed_data_dir, save_f)

        if os.path.exists(save_path):
            ds_processed = xr.open_dataset(save_path)

        else:
            print("get data")
            ds_raw = get_data(dir, var_list)
            ds_processed = process_data(ds_raw, var_list, mode=mode)
            print("save data")
            ds_processed.to_netcdf(save_path)

        ret[k] = ds_processed

    nrm_dict = get_mean_std(ret["historical"])
    for k in raw_data_dir_dict.keys():
        ret[k] = normalize_features(ret[k], nrm_dict["mean"], nrm_dict["std"])

    return ret["historical"], ret["ssp370"], nrm_dict
