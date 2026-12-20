"""Step 1 (W3): signal quality features from PTB-XL records100 (100 Hz, 10 s, 12 leads).

Run: python3 02_signal_quality.py [--limit N]
Output: out/features/features_quality.csv

Features (per record; max/median across 12 leads unless stated):
- q_flat_max / q_flat_mean : fraction of consecutive samples identical (flatline)
- q_sat_max               : fraction of samples with |x| >= 5 mV (gain 1000/mV)
- q_snr_min / q_snr_med   : 10*log10(var(x) / noise_var), noise_var = mean(diff2^2)/6
- q_rrcv / q_rpeak_ok     : RR CV and R-peak detectability on lead II (5-30 Hz bandpass)
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PTBXL = os.path.join(ROOT, "data", "raw",
                     "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3")
OUT = os.path.join(ROOT, "out", "features")

SOS = butter(2, [5 / 50, 30 / 50], btype="band", output="sos")


def record_features(fn):
    dat = np.fromfile(fn + ".dat", dtype=np.int16).reshape(-1, 12).astype(np.float64)
    d = np.diff(dat, axis=0)
    flat = np.mean(d == 0, axis=0)
    sat = np.mean(np.abs(dat) >= 5000.0, axis=0)
    var = np.var(dat, axis=0)
    d2 = np.diff(dat, n=2, axis=0)
    noise = np.mean(d2 ** 2, axis=0) / 6.0 + 1e-9
    snr = 10 * np.log10(var / noise + 1e-9)

    rrcv, ok = np.nan, 0
    try:
        y = sosfiltfilt(SOS, dat[:, 1])
        pk, _ = find_peaks(np.abs(y), distance=25)
        if len(pk) >= 4:
            rr = np.diff(pk)
            rrcv = float(np.std(rr) / np.mean(rr))
            hr = 6000.0 / np.mean(rr)
            ok = int(25 <= hr <= 220)
    except Exception:
        pass

    return {
        "q_flat_max": float(flat.max()),
        "q_flat_mean": float(flat.mean()),
        "q_sat_max": float(sat.max()),
        "q_snr_min": float(snr.min()),
        "q_snr_med": float(np.median(snr)),
        "q_rrcv": rrcv,
        "q_rpeak_ok": ok,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    db = pd.read_csv(os.path.join(PTBXL, "ptbxl_database.csv"),
                     usecols=["ecg_id", "filename_lr"])
    if args.limit:
        db = db.head(args.limit)

    rows = []
    t0 = time.time()
    for k, (eid, fn) in enumerate(zip(db["ecg_id"], db["filename_lr"])):
        f = record_features(os.path.join(PTBXL, fn))
        f["ecg_id"] = int(eid)
        rows.append(f)
        if (k + 1) % 2000 == 0:
            el = time.time() - t0
            print(f"{k + 1}/{len(db)}  {el:.0f}s  ({el / (k + 1) * 1000:.1f} ms/rec)",
                  flush=True)

    q = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    suffix = f"_limit{args.limit}" if args.limit else ""
    out = os.path.join(OUT, f"features_quality{suffix}.csv")
    q.to_csv(out, index=False)
    print("saved", out, q.shape)


if __name__ == "__main__":
    main()
