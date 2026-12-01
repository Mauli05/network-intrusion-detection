"""Generate a small, CIC-IDS2017-*format* sample dataset for testing the pipeline.

The real CIC-IDS2017 dataset (~2.8M flows, ~1 GB) is too large to ship with the
code. This script produces synthetic flows that follow the SAME file layout,
column names (including the leading spaces and the duplicated
"Fwd Header Length.1" column), label names, day-by-day attack schedule and
typical data-quality problems (inf values, NaNs, duplicate rows) of the real
data, so every step of the pipeline can be tested end to end.

The numbers are synthetic. Model scores on this sample are NOT comparable to
scores on the real dataset - always report results from the real data.

Usage:
    python scripts/make_sample_data.py --out data/sample --scale 1.0
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

# Day-by-day schedule mirrors the real CIC-IDS2017 capture week.
SCHEDULE = {
    "Monday-WorkingHours.pcap_ISCX.csv": {"BENIGN": 4000},
    "Tuesday-WorkingHours.pcap_ISCX.csv": {"BENIGN": 2400, "FTP-Patator": 350, "SSH-Patator": 300},
    "Wednesday-workingHours.pcap_ISCX.csv": {"BENIGN": 2400, "DoS Hulk": 700, "DoS GoldenEye": 250,
                                             "DoS slowloris": 200, "DoS Slowhttptest": 150},
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv": {"BENIGN": 2000, "Web Attack – Brute Force": 160,
                                                                "Web Attack – XSS": 90, "Web Attack – Sql Injection": 25,
                                                                "Infiltration": 40},
    "Friday-WorkingHours-Afternoon.pcap_ISCX.csv": {"BENIGN": 2600, "Bot": 200, "PortScan": 700, "DDoS": 700},
}

# Behaviour profile per label: (dst ports, fwd pkts (lam), bwd pkts (lam), fwd pkt len (mean, sd),
# bwd pkt len (mean, sd), log10 duration (mean, sd) in microseconds, flag probabilities, init window)
PROFILES = {
    "BENIGN": dict(ports=[80, 443, 53, 22, 8080, 123, 445, 3389, 137, 993], fwd=6, bwd=6, flen=(180, 160),
                   blen=(420, 380), dur=(5.2, 1.6), syn=0.15, fin=0.25, rst=0.05, psh=0.35, ack=0.45, urg=0.01,
                   win=(8192, 29200, 65535, -1, 256)),
    "DoS Hulk": dict(ports=[80], fwd=5, bwd=4, flen=(340, 60), blen=(1800, 600), dur=(5.0, 0.9),
                     syn=0.05, fin=0.1, rst=0.02, psh=0.6, ack=0.9, urg=0.0, win=(29200, 251)),
    "DoS GoldenEye": dict(ports=[80], fwd=7, bwd=5, flen=(260, 70), blen=(1500, 500), dur=(6.8, 0.5),
                          syn=0.05, fin=0.4, rst=0.05, psh=0.6, ack=0.9, urg=0.0, win=(29200, 235)),
    "DoS slowloris": dict(ports=[80], fwd=5, bwd=2, flen=(40, 15), blen=(0, 1), dur=(7.6, 0.3),
                          syn=0.1, fin=0.0, rst=0.1, psh=0.9, ack=0.9, urg=0.0, win=(29200,)),
    "DoS Slowhttptest": dict(ports=[80], fwd=4, bwd=2, flen=(30, 10), blen=(0, 1), dur=(7.7, 0.3),
                             syn=0.1, fin=0.0, rst=0.2, psh=0.9, ack=0.9, urg=0.0, win=(29200,)),
    "FTP-Patator": dict(ports=[21], fwd=10, bwd=14, flen=(12, 4), blen=(30, 8), dur=(6.7, 0.3),
                        syn=0.0, fin=0.2, rst=0.0, psh=0.95, ack=0.95, urg=0.0, win=(29200, 227)),
    "SSH-Patator": dict(ports=[22], fwd=20, bwd=30, flen=(80, 20), blen=(110, 30), dur=(7.0, 0.3),
                        syn=0.0, fin=0.1, rst=0.0, psh=0.95, ack=0.95, urg=0.0, win=(29200, 247)),
    "Web Attack – Brute Force": dict(ports=[80], fwd=4, bwd=3, flen=(170, 60), blen=(650, 200), dur=(6.7, 0.3),
                                          syn=0.0, fin=0.3, rst=0.0, psh=0.9, ack=0.9, urg=0.0, win=(29200, 235)),
    "Web Attack – XSS": dict(ports=[80], fwd=5, bwd=3, flen=(220, 80), blen=(700, 200), dur=(6.8, 0.3),
                                  syn=0.0, fin=0.3, rst=0.0, psh=0.9, ack=0.9, urg=0.0, win=(29200, 235)),
    "Web Attack – Sql Injection": dict(ports=[80], fwd=4, bwd=3, flen=(160, 50), blen=(500, 150), dur=(6.5, 0.4),
                                            syn=0.0, fin=0.3, rst=0.0, psh=0.9, ack=0.9, urg=0.0, win=(29200, 235)),
    # Infiltration: long, large outbound transfers (data staging / exfiltration)
    "Infiltration": dict(ports=[444, 135, 139, 445], fwd=180, bwd=20, flen=(1250, 150), blen=(90, 40), dur=(8.1, 0.4),
                         syn=0.2, fin=0.2, rst=0.2, psh=0.5, ack=0.6, urg=0.0, win=(8192, 65535), jitter=(1.5, 4.0)),
    # Bot: small, perfectly periodic C2 beacons (almost no timing jitter)
    "Bot": dict(ports=[8080], fwd=4, bwd=3, flen=(110, 30), blen=(130, 40), dur=(5.0, 1.2),
                syn=0.1, fin=0.3, rst=0.05, psh=0.7, ack=0.8, urg=0.0, win=(8192, 237), jitter=(0.0, 0.01)),
    "PortScan": dict(ports=None, fwd=1, bwd=1, flen=(0, 1), blen=(3, 2), dur=(1.6, 0.4),
                     syn=0.95, fin=0.0, rst=0.6, psh=0.0, ack=0.05, urg=0.0, win=(1024, 29200, 0)),
    "DDoS": dict(ports=[80], fwd=4, bwd=3, flen=(9, 6), blen=(2200, 900), dur=(6.1, 0.8),
                 syn=0.05, fin=0.05, rst=0.01, psh=0.3, ack=0.9, urg=0.0, win=(256, 229)),
}


def _flows(label: str, n: int, day_idx: int) -> pd.DataFrame:
    p = PROFILES[label]
    ports = RNG.integers(1, 65535, n) if p["ports"] is None else RNG.choice(p["ports"], n)
    fwd = np.maximum(1, RNG.poisson(p["fwd"], n))
    bwd = RNG.poisson(p["bwd"], n)
    flen_mean = np.clip(RNG.normal(*p["flen"], n), 0, 1460)
    blen_mean = np.clip(RNG.normal(*p["blen"], n), 0, 5800)
    blen_mean = np.where(bwd == 0, 0, blen_mean)
    duration = np.round(10 ** RNG.normal(*p["dur"], n)).astype(np.int64)
    duration[RNG.random(n) < 0.01] = 0                      # zero-length flows -> inf rates (real data quirk)
    tot_f = fwd * flen_mean
    tot_b = bwd * blen_mean
    secs = duration / 1e6
    with np.errstate(divide="ignore", invalid="ignore"):
        bytes_s = (tot_f + tot_b) / secs
        pkts_s = (fwd + bwd) / secs
        fwd_s = fwd / secs
        bwd_s = bwd / secs
    iat_mean = duration / np.maximum(fwd + bwd - 1, 1)
    flag = lambda pr: (RNG.random(n) < pr).astype(int)  # noqa: E731
    pkt_mean = (tot_f + tot_b) / (fwd + bwd)
    df = pd.DataFrame({
        "Flow ID": [f"192.168.10.{RNG.integers(2, 60)}-{RNG.integers(1, 255)}.{RNG.integers(0, 255)}.0.1-{x}" for x in ports],
        " Source IP": np.where(label == "BENIGN", "192.168.10." + pd.Series(RNG.integers(2, 60, n)).astype(str),
                               "172.16.0." + pd.Series(RNG.integers(1, 5, n)).astype(str)),
        " Source Port": RNG.integers(1024, 65535, n),
        " Destination IP": "192.168.10." + pd.Series(RNG.integers(2, 60, n)).astype(str),
        " Destination Port": ports,
        " Protocol": np.where(np.isin(ports, [53, 123, 137]), 17, 6),
        " Timestamp": pd.Timestamp("2017-07-03 08:00") + pd.to_timedelta(day_idx, "D")
        + pd.to_timedelta(RNG.integers(0, 9 * 3600, n), "s"),
        " Flow Duration": duration,
        " Total Fwd Packets": fwd,
        " Total Backward Packets": bwd,
        "Total Length of Fwd Packets": np.round(tot_f),
        " Total Length of Bwd Packets": np.round(tot_b),
        " Fwd Packet Length Max": np.round(flen_mean * RNG.uniform(1.0, 2.0, n)),
        " Fwd Packet Length Mean": flen_mean,
        "Bwd Packet Length Max": np.round(blen_mean * RNG.uniform(1.0, 2.0, n)),
        " Bwd Packet Length Mean": blen_mean,
        "Flow Bytes/s": bytes_s,
        " Flow Packets/s": pkts_s,
        " Flow IAT Mean": iat_mean,
        " Flow IAT Std": iat_mean * RNG.uniform(*p.get("jitter", (0.1, 1.5)), n),
        " Flow IAT Max": iat_mean * RNG.uniform(1.0, 3.0, n),
        "Fwd IAT Mean": iat_mean * RNG.uniform(0.8, 1.6, n),
        "Bwd IAT Mean": iat_mean * RNG.uniform(0.8, 1.6, n),
        "Fwd PSH Flags": flag(p["psh"] * 0.3),
        " Fwd Header Length": fwd * RNG.choice([20, 32, 40], n),
        " Bwd Header Length": bwd * RNG.choice([20, 32, 40], n),
        "Fwd Packets/s": fwd_s,
        " Bwd Packets/s": bwd_s,
        " Min Packet Length": np.zeros(n, dtype=int),
        " Max Packet Length": np.round(np.maximum(flen_mean, blen_mean) * RNG.uniform(1.0, 2.0, n)),
        " Packet Length Mean": pkt_mean,
        " Packet Length Std": pkt_mean * RNG.uniform(0.2, 1.2, n),
        "FIN Flag Count": flag(p["fin"]),
        " SYN Flag Count": flag(p["syn"]),
        " RST Flag Count": flag(p["rst"]),
        " PSH Flag Count": flag(p["psh"]),
        " ACK Flag Count": flag(p["ack"]),
        " URG Flag Count": flag(p["urg"]),
        " Down/Up Ratio": np.round(bwd / fwd),
        " Average Packet Size": pkt_mean * (fwd + bwd + 1) / (fwd + bwd),
        "Init_Win_bytes_forward": RNG.choice(p["win"], n),
        " Init_Win_bytes_backward": RNG.choice((-1, 0, 235, 29200, 65535), n),
        " act_data_pkt_fwd": np.maximum(0, fwd - RNG.integers(0, 3, n)),
        "Active Mean": np.where(RNG.random(n) < 0.3, duration * RNG.uniform(0.05, 0.5, n), 0),
        "Idle Mean": np.where(duration > 5e6, duration * RNG.uniform(0.3, 0.9, n), 0),
        " Label": label,
    })
    df[" Fwd Header Length.1"] = df[" Fwd Header Length"]  # duplicated column, exactly like the real CSVs
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/sample")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply row counts (e.g. 0.2 for a tiny set)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for day_idx, (fname, plan) in enumerate(SCHEDULE.items()):
        parts = [_flows(lbl, max(5, int(n * args.scale)), day_idx) for lbl, n in plan.items()]
        df = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=day_idx)
        # real-data quirks: a few NaNs and exact duplicate rows
        nan_idx = df.sample(frac=0.002, random_state=1).index
        df.loc[nan_idx, "Flow Bytes/s"] = np.nan
        df = pd.concat([df, df.sample(frac=0.01, random_state=2)], ignore_index=True)
        num = df.select_dtypes("number").columns
        df[num] = df[num].round(3)
        df.to_csv(out / fname, index=False)
        print(f"{fname:<60} {len(df):>6} rows  {df[' Label'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
