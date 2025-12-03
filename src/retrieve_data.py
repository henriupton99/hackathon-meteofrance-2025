#!/usr/bin/env python3
import os
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
from datetime import datetime

# Création dossier logs
os.makedirs("logs", exist_ok=True)

# Nom du fichier log avec date
logfile = f"logs/download_{datetime.now().strftime('%Y-%m-%d')}.log"

logging.basicConfig(
    filename=logfile,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)


def log(message):
    print(message)
    logging.info(message)


BASE_URL = "https://object.files.data.gouv.fr/meteofrance-drias/SocleM-Climat-2025/RCM/EURO-CORDEX/EUR-12"

# Exemple de dictionnaire
models = {
    "CMCC-CM2-SR5": {
        "members": ["r1i1p1f1"],
        "corrections": ["CNRM-ALADIN64E1"],
        "scenarios": ["historical", "ssp370"],
        "step": ["day"],
        "variables": [
            "tasminAdjust",
            "tasmaxAdjust",
            "prAdjust",
            "rsdsAdjust",
            "sfcWindAdjust",
        ],
    },
    "NorESM2-MM": {
        "members": ["r1i1p1f1"],
        "corrections": ["CNRM-ALADIN64E1"],
        "scenarios": ["historical", "ssp370"],
        "step": ["day"],
        "variables": [
            "tasminAdjust",
            "tasmaxAdjust",
            "prAdjust",
            "rsdsAdjust",
            "sfcWindAdjust",
        ],
    },
}


# Pour nommer le fichier final correctement selon les conventions DRIAS
def build_filename(model, scenario, member, correction, variable, period, cdft_mode):
    return f"{variable}_FR-Metro_{model}_{scenario}_{member}_CNRM-MF_{correction}_v1-r1_MF-CDFt-{cdft_mode}-1985-2014_day_{period}.nc"


def build_url(model, scenario, member, correction, step, variable, period, cdft_mode):
    filename = build_filename(
        model, scenario, member, correction, variable, period, cdft_mode
    )
    return (
        f"{BASE_URL}/{model}/{member}/{correction}/"
        f"{scenario}/{step}/{variable}/version-hackathon-102025/{filename}"
    )


# Téléchargement d’un fichier
def download_file(url, output_root):
    local_path = os.path.join(output_root, url.replace(BASE_URL + "/", ""))

    os.makedirs(os.path.dirname(local_path), exist_ok=True)

    try:
        response = requests.get(url, stream=True)
        if response.status_code == 200:
            with open(local_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
            log(f"OK   → {local_path}")
            return True
        else:
            log(f"FAIL → {url} (HTTP {response.status_code})")
            return False
    except Exception as e:
        log(f"ERROR → {url} ({e})")
        return False


# Construction de toutes les URLs
def build_all_urls(models):
    urls = []
    for model, params in models.items():
        for member in params["members"]:
            for correction in params["corrections"]:
                for scenario in params["scenarios"]:
                    for step in params["step"]:
                        for variable in params["variables"]:
                            period = (
                                "19500101-20141231"
                                if scenario == "historical"
                                else "20150101-21001231"
                            )

                            cdft_mode = (
                                "ANASTASIA-SAFRAN"
                                if variable in ["tasminAdjust", "tasmaxAdjust"]
                                else "SAFRAN"
                            )
                            urls.append(
                                build_url(
                                    model,
                                    scenario,
                                    member,
                                    correction,
                                    step,
                                    variable,
                                    period,
                                    cdft_mode,
                                )
                            )
    return urls


# Téléchargement parallèle
def download_all(models, output_root="output", max_workers=5):
    urls = build_all_urls(models)
    print(f"→ {len(urls)} fichiers à télécharger")

    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(download_file, url, output_root): url for url in urls
        }

        for future in as_completed(futures):
            result = future.result()
            print(result)
            results.append(result)

    return results


if __name__ == "__main__":
    download_all(
        models,
        output_root="/mnt/GVD_R38/work/HACKATHON/data/RCM/EURO-CORDEX/EUR-12",
        max_workers=8,
    )
