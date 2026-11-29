"""
build_common_subsets.py — produce UCI 2015 and Tan 2018 CSVs restricted
to the common set of conceptually-overlapping features, with shared
canonical column names and the UCI label convention (Result in {-1, +1}).

Usage (from the ipr_package/ folder):
    python build_common_subsets.py \
        --uci   ../data/raw/uci2015/uci2015_phishing.csv \
        --tan   ../data/raw/tan2018/tan2018_phishing_adapted.csv \
        --out-dir ../data/common

Outputs:
    <out-dir>/uci2015_common.csv
    <out-dir>/tan2018_common.csv
    <out-dir>/feature_mapping.json
"""
import argparse
import json
from pathlib import Path

import pandas as pd

# UCI feature name -> Tan feature name, by shared concept.
# Keys are canonical names used in BOTH output CSVs.
COMMON_FEATURES = {
    # canonical          UCI 2015 name             Tan 2018 name
    "ext_hyperlinks":   ("URL_of_Anchor",         "PctExtHyperlinks"),
    "ext_resources":    ("Request_URL",           "PctExtResourceUrls"),
    "has_ip":           ("having_IP_Address",     "IpAddress"),
    "many_subdomains":  ("having_Sub_Domain",     "DomainInSubdomains"),
    "double_slash":     ("double_slash_redirecting", "DoubleSlashInPath"),
    "external_favicon": ("Favicon",               "ExtFavicon"),
    "abnormal_sfh":     ("SFH",                   "AbnormalFormAction"),
    "submits_email":    ("Submitting_to_email",   "SubmitInfoToEmail"),
    "has_iframe":       ("Iframe",                "IframeOrFrame"),
    "right_click_off":  ("RightClick",            "RightClickDisabled"),
    "popup":            ("popUpWidnow",           "PopUpWindow"),
    "https_ok":         ("SSLfinal_State",        "HttpsInHostname"),
}


def build_subset(df, name_map, dataset_name):
    """Pick the requested columns from df, rename to canonical names."""
    missing = [src for src in name_map.values() if src not in df.columns]
    if missing:
        raise KeyError(
            f"{dataset_name}: columns not found: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )
    sub = df[list(name_map.values()) + ["Result"]].copy()
    rename = {src: canonical for canonical, src in name_map.items()}
    sub = sub.rename(columns=rename)
    return sub


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--uci", required=True, help="UCI 2015 CSV (Result in {-1, +1})")
    p.add_argument("--tan", required=True, help="Tan 2018 CSV (Result in {-1, +1})")
    p.add_argument("--out-dir", default="../data/common")
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # UCI name per canonical
    uci_map = {canon: srcs[0] for canon, srcs in COMMON_FEATURES.items()}
    # Tan name per canonical
    tan_map = {canon: srcs[1] for canon, srcs in COMMON_FEATURES.items()}

    print(f"[1/3] Loading UCI 2015: {args.uci}")
    uci = pd.read_csv(args.uci)
    print(f"      shape: {uci.shape}")
    uci_sub = build_subset(uci, uci_map, "UCI 2015")
    print(f"      common subset shape: {uci_sub.shape}")
    print(f"      Result distribution: {uci_sub['Result'].value_counts().to_dict()}")

    print(f"\n[2/3] Loading Tan 2018: {args.tan}")
    tan = pd.read_csv(args.tan)
    print(f"      shape: {tan.shape}")
    tan_sub = build_subset(tan, tan_map, "Tan 2018")
    print(f"      common subset shape: {tan_sub.shape}")
    print(f"      Result distribution: {tan_sub['Result'].value_counts().to_dict()}")

    print(f"\n[3/3] Writing outputs")
    uci_out = out / "uci2015_common.csv"
    tan_out = out / "tan2018_common.csv"
    map_out = out / "feature_mapping.json"
    uci_sub.to_csv(uci_out, index=False)
    tan_sub.to_csv(tan_out, index=False)
    with map_out.open("w") as f:
        json.dump(
            {
                "canonical_features": list(COMMON_FEATURES.keys()),
                "mapping": {
                    canon: {"uci2015": uci_src, "tan2018": tan_src}
                    for canon, (uci_src, tan_src) in COMMON_FEATURES.items()
                },
            },
            f,
            indent=2,
        )
    print(f"      -> {uci_out}")
    print(f"      -> {tan_out}")
    print(f"      -> {map_out}")

    print("\nDone.")
    print(f"\nNow run stability.py on each common subset:")
    print(f"  python stability.py --data {uci_out} --out ../results/uci_common")
    print(f"  python stability.py --data {tan_out} --out ../results/tan_common")


if __name__ == "__main__":
    main()
