import xarray as xr


def get_mean_std(ds: xr.Dataset) -> dict[str, xr.DataArray]:
    feat = ds["features"]
    mean, std = feat.mean(dim=("y", "x")), feat.std(dim=("y", "x"))
    std = std.where(std > 0, other=1.0)
    return {"mean": mean, "std": std}


def normalize_features(ds: xr.Dataset, mean: xr.DataArray, std: xr.DataArray) -> xr.Dataset:
    feat_norm = (ds["features"] - mean) / std
    ds_norm = ds.copy()
    ds_norm["features"] = feat_norm
    return ds_norm


def denormalize_features(ds: xr.Dataset, mean: xr.DataArray, std: xr.DataArray) -> xr.Dataset:
    feat_unnorm = std * ds["features"] + mean
    ds_unnorm = ds.copy()
    ds_unnorm["features"] = feat_unnorm
    return ds_unnorm


def format_celltext(v: float) -> str:
    if abs(v) >= 1e-2:
        return f"{v:.2f}"
    else:
        return f"{v:.2e}"
    