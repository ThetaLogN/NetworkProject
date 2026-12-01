"""Prepara dataset/CICIDS2018.csv a partire dai CSV giornalieri grezzi di CSE-CIC-IDS2018.

Funzionalita':
  - Legge in streaming (a chunk) tutti i CSV in dataset/cicids18/
  - Rimuove righe di intestazione duplicate (Label == 'Label')
  - Rimuove colonne non numeriche/identificative non uniformi tra i giorni
    (Flow ID, Src IP, Src Port, Dst IP, Timestamp)
  - Allinea tutte le 78 feature numeriche comuni + Label
  - Converte a numerico e scarta righe con NaN o inf/-inf
  - Esegue un campionamento stratificato deterministico (seed=42) preservando al 100% le classi rare
  - Accorpa le etichette nelle 6 macrocategorie: Benign, DOS, Bruteforce, Bot, Infiltration, Web attack
"""

import argparse
import glob
import os
from collections import Counter

import numpy as np
import pandas as pd

DROP_COLS = {"Flow ID", "Src IP", "Src Port", "Dst IP", "Timestamp"}

MACRO_CATEGORY_MAP = {
    "Benign": "Benign",
    "DDOS attack-HOIC": "DOS",
    "DDoS attacks-LOIC-HTTP": "DOS",
    "DoS attacks-Hulk": "DOS",
    "DoS attacks-SlowHTTPTest": "DOS",
    "DoS attacks-GoldenEye": "DOS",
    "DoS attacks-Slowloris": "DOS",
    "DDOS attack-LOIC-UDP": "DOS",
    "FTP-BruteForce": "Bruteforce",
    "SSH-Bruteforce": "Bruteforce",
    "Bot": "Bot",
    "Infilteration": "Infiltration",
    "Infiltration": "Infiltration",
    "Brute Force -Web": "Web attack",
    "Brute Force -XSS": "Web attack",
    "SQL Injection": "Web attack",
}


def get_common_columns(csv_files):
    common = None
    ordered_ref = None
    for path in csv_files:
        cols = [c.strip() for c in pd.read_csv(path, nrows=0).columns]
        filtered = [c for c in cols if c not in DROP_COLS]
        if common is None:
            common = set(filtered)
            ordered_ref = filtered
        else:
            common &= set(filtered)
    return [c for c in ordered_ref if c in common]


def count_labels(csv_files, chunksize=500_000):
    counts = Counter()
    for path in csv_files:
        for chunk in pd.read_csv(path, usecols=["Label"], chunksize=chunksize, low_memory=False):
            labels = chunk["Label"].dropna().astype(str).str.strip()
            labels = labels[labels != "Label"]
            counts.update(labels.value_counts().to_dict())
    return counts


def compute_target_counts(counts, total_target, rare_threshold=2000):
    total_available = sum(counts.values())
    if total_target >= total_available:
        return dict(counts)

    targets = {}
    remaining_budget = total_target
    large_classes = {}

    for cls, cnt in counts.items():
        if cnt <= rare_threshold:
            targets[cls] = cnt
            remaining_budget -= cnt
        else:
            large_classes[cls] = cnt

    if remaining_budget <= 0:
        raise ValueError(
            f"Il budget ({total_target}) non basta per le classi rare ({total_target - remaining_budget})."
        )

    large_total = sum(large_classes.values())
    for cls, cnt in large_classes.items():
        prop = int(round(remaining_budget * (cnt / large_total)))
        targets[cls] = min(cnt, max(rare_threshold, prop))

    diff = total_target - sum(targets.values())
    if diff != 0 and large_classes:
        biggest_cls = max(large_classes, key=large_classes.get)
        targets[biggest_cls] = max(1, min(counts[biggest_cls], targets[biggest_cls] + diff))

    return targets


def clean_chunk(df, common_cols):
    df.columns = df.columns.str.strip()
    df = df[common_cols].copy()
    df["Label"] = df["Label"].astype(str).str.strip()
    df = df[df["Label"] != "Label"]

    feature_cols = [c for c in common_cols if c != "Label"]
    for col in feature_cols:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    return df


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Prepara dataset/CICIDS2018.csv pulito e stratificato.")
    parser.add_argument("--input-dir", default=os.path.join(base_dir, "cicids18"),
                        help="Cartella contenente i CSV giornalieri di CIC-IDS2018")
    parser.add_argument("--output", default=os.path.join(base_dir, "CICIDS2018.csv"),
                        help="Percorso del CSV unificato di output")
    parser.add_argument("--sample-size", type=int, default=200_000,
                        help="Numero totale di righe del campione stratificato")
    parser.add_argument("--rare-threshold", type=int, default=2000,
                        help="Soglia sotto la quale le classi vengono preservate al 100%%")
    parser.add_argument("--keep-subclasses", action="store_true",
                        help="Mantiene le 15 classi originali invece di accorparle nelle 6 macrocategorie")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    csv_files = sorted(glob.glob(os.path.join(args.input_dir, "*.csv")))
    if not csv_files:
        raise FileNotFoundError(f"Nessun file CSV trovato in {args.input_dir}")

    print(f"Trovati {len(csv_files)} file CSV in {args.input_dir}")
    common_cols = get_common_columns(csv_files)
    counts = count_labels(csv_files)
    targets = compute_target_counts(counts, args.sample_size, args.rare_threshold)

    rng = np.random.default_rng(args.seed)
    sampled_parts = {cls: [] for cls in targets}

    for path in csv_files:
        print(f"  Elaborazione {os.path.basename(path)}...")
        for chunk in pd.read_csv(path, chunksize=250_000, low_memory=False):
            chunk.columns = chunk.columns.str.strip()
            chunk = chunk[chunk["Label"].astype(str).str.strip() != "Label"]
            labels = chunk["Label"].astype(str).str.strip()

            keep_indices = []
            for cls, grp_idx in chunk.groupby(labels).groups.items():
                if cls not in targets:
                    continue
                prob = min(1.0, (targets[cls] * 1.05) / counts[cls])
                if prob >= 1.0:
                    keep_indices.append(grp_idx)
                else:
                    mask = rng.random(len(grp_idx)) < prob
                    if mask.any():
                        keep_indices.append(grp_idx[mask])

            if not keep_indices:
                continue

            sub = chunk.loc[np.concatenate(keep_indices)]
            sub = clean_chunk(sub, common_cols)
            for cls, grp in sub.groupby("Label"):
                sampled_parts[cls].append(grp)

    final_parts = []
    for cls, tgt in targets.items():
        if not sampled_parts[cls]:
            continue
        cls_df = pd.concat(sampled_parts[cls], ignore_index=True)
        if len(cls_df) > tgt:
            cls_df = cls_df.sample(n=tgt, random_state=args.seed)
        final_parts.append(cls_df)

    final_df = pd.concat(final_parts, ignore_index=True)
    if not args.keep_subclasses:
        final_df["Label"] = final_df["Label"].map(MACRO_CATEGORY_MAP)

    final_df = final_df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    final_df.to_csv(args.output, index=False)
    print(f"\nDataset salvato in: {args.output} (Shape: {final_df.shape})")


if __name__ == "__main__":
    main()
