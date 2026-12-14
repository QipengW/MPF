"""Prepare an aligned, observed multivariate river benchmark."""

import argparse
import csv
import hashlib
import io
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np


DATA = Path(__file__).resolve().parent / "data"
CAMELS_SITE = "39001"
CAMELS = DATA / "camels_gb_v2_thames_39001.csv"
CAMELS_URL = (
    "https://catalogue.ceh.ac.uk/datastore/eidchub/"
    "9a46d428-958f-4ac1-86eb-94eee70c0955/"
    "Catchment_Timeseries/hydro-meteorological/daily/"
    "camels_gb_v2_hydromet_daily_timeseries_39001_19701001-20220930.csv"
)
CAMELS_CHANNELS = {
    "precipitation_haduk": "mm/day",
    "pet_hydrope": "mm/day",
    "temperature_haduk": "degC",
    "discharge_vol": "m3/s",
}


def longest_complete(values, days):
    complete = np.isfinite(values).all(axis=1)
    changes = np.flatnonzero(np.diff(np.r_[False, complete, False]))
    if not len(changes):
        raise ValueError("The prespecified channels share no complete observation dates.")
    starts, ends = changes[::2], changes[1::2]
    index = int(np.argmax(ends - starts))
    a, b = starts[index], ends[index]
    aligned = values[a:b]
    if len(aligned) // 5 < 336 or not np.isfinite(aligned).all():
        raise ValueError("Insufficient consecutive daily observations for the proposed split.")
    return aligned, days[a:b]


def camels(source):
    rows = list(csv.DictReader(io.StringIO(source.decode("utf-8-sig"))))
    days = [date.fromisoformat(row["date"]) for row in rows]
    if (
        days[0] != date(1970, 10, 1)
        or days[-1] != date(2022, 9, 30)
        or any(b - a != timedelta(days=1) for a, b in zip(days, days[1:]))
    ):
        raise ValueError("Incomplete Thames 39001 release.")
    matrix = np.array(
        [[float(row[key] or "nan") for key in CAMELS_CHANNELS] for row in rows], dtype=np.float32
    )
    values, selected = longest_complete(matrix, days)
    return (
        values,
        selected,
        tuple(CAMELS_CHANNELS),
        {
            "dataset": "CAMELS-GB v2, Thames at Kingston",
            "provider": "UK Centre for Ecology & Hydrology Environmental Information Data Centre",
            "requested_url": CAMELS_URL,
            "doi": "https://doi.org/10.5285/9a46d428-958f-4ac1-86eb-94eee70c0955",
            "site_id": CAMELS_SITE,
            "channels": [
                {"name": key, "unit": unit, "missing_in_request": int(count)}
                for (key, unit), count in zip(
                    CAMELS_CHANNELS.items(), np.isnan(matrix).sum(axis=0)
                )
            ],
            "preprocessing": (
                "Retained the longest consecutive complete run in four distinct, "
                "prespecified hydro-meteorological variables at this single catchment. "
                "No imputation or normalization."
            ),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv",
        type=Path,
        nargs="?",
        default=CAMELS,
        help="CAMELS-GB v2 daily series for the Thames at Kingston",
    )
    args = parser.parse_args()
    DATA.mkdir(exist_ok=True)
    source = args.csv.read_bytes()
    values, days, channels, provenance = camels(source)
    path = DATA / "Geoscience.npz"
    np.savez_compressed(
        path, values=values, dates=[day.isoformat() for day in days], channels=channels
    )
    provenance.update(
        frequency="1 day",
        start=days[0].isoformat(),
        end=days[-1].isoformat(),
        shape=list(values.shape),
        source_sha256=hashlib.sha256(source).hexdigest(),
        npz_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    path.with_suffix(".json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"{path.name} {values.shape} from {days[0]} through {days[-1]}")


if __name__ == "__main__":
    main()
