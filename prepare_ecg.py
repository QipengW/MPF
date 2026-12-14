"""Create independent ECG feature series from the official MIT-BIH 1.0.0 release."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile
from urllib.request import urlopen

import numpy as np


BASES = (
    "https://physionet-open.s3.amazonaws.com/mitdb/1.0.0/",
    "https://physionet.org/files/mitdb/1.0.0/",
)
LEADS = ("MLII", "V1")
RATE = 360


def get(name, expected=None):
    failures = []
    for base in BASES:
        url = base + name
        try:
            with urlopen(url, timeout=40) as response:
                data = response.read()
            if expected is not None and hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Official SHA256 did not match {name}")
            return data, url
        except (OSError, ValueError) as error:
            failures.append(f"{url}: {error}")
    raise RuntimeError("\n".join(failures))


def read_header(name, raw):
    lines = [
        line.split()
        for line in raw.decode("ascii").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    identity, channels, rate, length, *_ = lines[0]
    if identity != name or int(channels) != 2 or float(rate.split("/")[0]) != RATE:
        raise ValueError(f"Incompatible WFDB header in {name}")
    signal = lines[1:]
    if len(signal) != 2 or any(row[0] != name + ".dat" or row[1] != "212" for row in signal):
        raise ValueError(f"Expected a simultaneous two-channel WFDB format 212 file in {name}")
    return int(length), signal


def decode(payload, length, descriptions, record):
    if len(payload) != length * 3:
        raise ValueError(f"Incorrect signal bytes for {record}")
    raw = np.frombuffer(payload, dtype=np.uint8).reshape(length, 3).astype(np.int16)
    values = np.stack(
        (raw[:, 0] | ((raw[:, 1] & 15) << 8), raw[:, 2] | ((raw[:, 1] & 240) << 4)), axis=1
    )
    values = (values ^ 2048) - 2048
    expected_first = np.array([int(row[5]) for row in descriptions])
    expected_sum = np.array([int(row[6]) & 65535 for row in descriptions])
    if not np.array_equal(values[0], expected_first) or not np.array_equal(
        values.sum(axis=0, dtype=np.int64) & 65535, expected_sum
    ):
        raise ValueError(f"Failed WFDB first-sample or checksum confirmation for {record}")
    return values


def to_features(values, descriptions, names, record):
    order = [names.index(lead) for lead in LEADS]
    if np.any(values[:, order] == -2048):
        raise ValueError("WFDB missing-value sentinel in selected signals")
    gains = []
    for index in order:
        gain_spec, _, units = descriptions[index][2].partition("/")
        gain = float(gain_spec.split("(")[0])
        if not np.isfinite(gain) or gain <= 0 or units not in ("", "mV"):
            raise ValueError(f"Incompatible WFDB calibration for {record}")
        gains.append(1000.0 / gain)
    steps = len(values) // RATE
    frames = values[: steps * RATE, order].reshape(steps, RATE, len(LEADS)).astype(np.float32)
    # The constant ADC-zero/baseline offset cancels when demeaning within each second.
    frames -= frames.mean(axis=1, keepdims=True)
    frames *= np.array(gains, dtype=np.float32)[None, None, :]
    hann = np.hanning(RATE + 1)[:-1].astype(np.float32)
    fft = np.fft.rfft(frames * hann[None, :, None], axis=1)[:, 1:41]
    power = 2 * np.square(np.abs(fft)).sum(axis=1) / (RATE * np.square(hann).sum())
    result = np.log1p(power).astype(np.float32)
    if result.shape != (steps, len(LEADS)) or not np.isfinite(result).all():
        raise ValueError(f"Nonfinite or invalid ECG features from {record}")
    return result


def atomic_npz(path, **arrays):
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as handle:
        scratch = Path(handle.name)
    try:
        np.savez(scratch, **arrays)
        scratch.replace(path)
    finally:
        scratch.unlink(missing_ok=True)


def prepare(output, workers):
    checksums, checksums_url = get("SHA256SUMS.txt")
    hashes = {
        name: sha
        for sha, name in (
            line.split(maxsplit=1)
            for line in checksums.decode("ascii").splitlines()
            if line.strip()
        )
    }
    record_list, records_url = get("RECORDS", hashes["RECORDS"])
    records = record_list.decode("ascii").split()
    if (
        len(records) != 48
        or len(set(records)) != 48
        or any(not name.isdecimal() for name in records)
    ):
        raise ValueError("Expected the official 48-record MIT-BIH list")

    def one(record):
        hea = record + ".hea"
        header, hea_url = get(hea, hashes[hea])
        length, descriptions = read_header(record, header)
        names = [row[8].upper() for row in descriptions]
        subject = "201" if record == "202" else record
        row = dict(
            recording=record,
            subject=subject,
            native_leads=names,
            header_url=hea_url,
            header_sha256=hashes[hea],
            native_samples=length,
        )
        if not set(LEADS).issubset(names):
            return None, dict(row, excluded="does not contain both MLII and V1")
        dat = record + ".dat"
        data, dat_url = get(dat, hashes[dat])
        try:
            features = to_features(
                decode(data, length, descriptions, record), descriptions, names, record
            )
        except ValueError as error:
            if str(error) != "WFDB missing-value sentinel in selected signals":
                raise
            return None, dict(row, data_url=dat_url, data_sha256=hashes[dat], excluded=str(error))
        row.update(data_url=dat_url, data_sha256=hashes[dat], rows=len(features))
        return features, row

    arrays, kept, excluded = [], [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (feature, info) in enumerate(pool.map(one, records), start=1):
            if feature is None:
                excluded.append(info)
            else:
                arrays.append(feature)
                kept.append(info)
            if i % 8 == 0 or i == len(records):
                print(
                    f"MIT-BIH checked {i}/{len(records)} records, retained {len(kept)}", flush=True
                )
    if not kept:
        raise ValueError("No MIT-BIH recordings retain the requested common leads")
    output.parent.mkdir(parents=True, exist_ok=True)
    offsets = np.r_[0, np.cumsum([row["rows"] for row in kept], dtype=np.int64)]
    channels = np.asarray(LEADS)
    subjects = np.asarray([row["subject"] for row in kept])
    recordings = np.asarray([row["recording"] for row in kept])
    values = np.ascontiguousarray(np.concatenate(arrays), dtype=np.float32)
    atomic_npz(
        output,
        values=values,
        offsets=offsets,
        subjects=subjects,
        recordings=recordings,
        channels=channels,
        step_seconds=np.array(1),
    )
    metadata = dict(
        source="https://physionet.org/content/mitdb/1.0.0/",
        doi="10.13026/C2F305",
        license="Open Data Commons Attribution License v1.0",
        citation="Moody and Mark (2005)",
        records_url=records_url,
        records_sha256=hashes["RECORDS"],
        checksum_url=checksums_url,
        checksums_sha256=hashlib.sha256(checksums).hexdigest(),
        selection="Keep only recordings whose official metadata contains both MLII and V1; preserve official order",
        subjects=int(len(np.unique(subjects))),
        original_record_count=48,
        source_rate_hz=RATE,
        step_seconds=1,
        channels=LEADS,
        rows=int(offsets[-1]),
        feature="One-second per-lead log1p(1–40 Hz Hann periodogram power in microvolt squared), after per-window demeaning",
        recording_identity="Records 201 and 202 originate from the same subject; both map to subject 201",
        output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        recordings=kept,
        excluded=excluded,
    )
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(
        f"ECG.npz: {values.shape}, {len(kept)} recordings, {metadata['subjects']} subjects",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "data" / "ECG.npz")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    prepare(args.output, args.workers)
