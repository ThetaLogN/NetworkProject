"""Fase 1 (selezione canali) per DeepInsight-3D su CICIDS2018 / CICIDS2017.

Costruisce 3 layer ALLINEATI a partire dalle direzioni del flusso di rete:
  - fwd:   la metrica misurata in direzione forward (22 elementi)
  - bwd:   la stessa metrica misurata in direzione backward (22 elementi)
  - ratio: canale derivato (fwd / (bwd + eps)), mantiene l'allineamento spaziale
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)

DIRECTIONAL_PAIRS_2017 = [
    ("Total Packets",        "Total Fwd Packets",          "Total Backward Packets"),
    ("Total Length",         "Total Length of Fwd Packets", "Total Length of Bwd Packets"),
    ("Packet Length Max",    "Fwd Packet Length Max",      "Bwd Packet Length Max"),
    ("Packet Length Min",    "Fwd Packet Length Min",      "Bwd Packet Length Min"),
    ("Packet Length Mean",   "Fwd Packet Length Mean",     "Bwd Packet Length Mean"),
    ("Packet Length Std",    "Fwd Packet Length Std",      "Bwd Packet Length Std"),
    ("IAT Total",            "Fwd IAT Total",              "Bwd IAT Total"),
    ("IAT Mean",             "Fwd IAT Mean",               "Bwd IAT Mean"),
    ("IAT Std",              "Fwd IAT Std",                "Bwd IAT Std"),
    ("IAT Max",              "Fwd IAT Max",                "Bwd IAT Max"),
    ("IAT Min",              "Fwd IAT Min",                "Bwd IAT Min"),
    ("PSH Flags",            "Fwd PSH Flags",              "Bwd PSH Flags"),
    ("URG Flags",            "Fwd URG Flags",              "Bwd URG Flags"),
    ("Header Length",        "Fwd Header Length",          "Bwd Header Length"),
    ("Packets/s",            "Fwd Packets/s",              "Bwd Packets/s"),
    ("Avg Segment Size",     "Avg Fwd Segment Size",       "Avg Bwd Segment Size"),
    ("Avg Bytes/Bulk",       "Fwd Avg Bytes/Bulk",         "Bwd Avg Bytes/Bulk"),
    ("Avg Packets/Bulk",     "Fwd Avg Packets/Bulk",       "Bwd Avg Packets/Bulk"),
    ("Avg Bulk Rate",        "Fwd Avg Bulk Rate",          "Fwd Avg Bulk Rate"),
    ("Subflow Packets",      "Subflow Fwd Packets",        "Subflow Bwd Packets"),
    ("Subflow Bytes",        "Subflow Fwd Bytes",          "Subflow Bwd Bytes"),
    ("Init_Win_bytes",       "Init_Win_bytes_forward",     "Init_Win_bytes_backward"),
]

DIRECTIONAL_PAIRS_2018 = [
    ("Total Packets",        "Tot Fwd Pkts",               "Tot Bwd Pkts"),
    ("Total Length",         "TotLen Fwd Pkts",            "TotLen Bwd Pkts"),
    ("Packet Length Max",    "Fwd Pkt Len Max",            "Bwd Pkt Len Max"),
    ("Packet Length Min",    "Fwd Pkt Len Min",            "Bwd Pkt Len Min"),
    ("Packet Length Mean",   "Fwd Pkt Len Mean",           "Bwd Pkt Len Mean"),
    ("Packet Length Std",    "Fwd Pkt Len Std",            "Bwd Pkt Len Std"),
    ("IAT Total",            "Fwd IAT Tot",                "Bwd IAT Tot"),
    ("IAT Mean",             "Fwd IAT Mean",               "Bwd IAT Mean"),
    ("IAT Std",              "Fwd IAT Std",                "Bwd IAT Std"),
    ("IAT Max",              "Fwd IAT Max",                "Bwd IAT Max"),
    ("IAT Min",              "Fwd IAT Min",                "Bwd IAT Min"),
    ("PSH Flags",            "Fwd PSH Flags",              "Bwd PSH Flags"),
    ("URG Flags",            "Fwd URG Flags",              "Bwd URG Flags"),
    ("Header Length",        "Fwd Header Len",             "Bwd Header Len"),
    ("Packets/s",            "Fwd Pkts/s",                 "Bwd Pkts/s"),
    ("Avg Segment Size",     "Fwd Seg Size Avg",           "Bwd Seg Size Avg"),
    ("Avg Bytes/Bulk",       "Fwd Byts/b Avg",             "Bwd Byts/b Avg"),
    ("Avg Packets/Bulk",     "Fwd Pkts/b Avg",             "Bwd Pkts/b Avg"),
    ("Avg Bulk Rate",        "Fwd Blk Rate Avg",           "Bwd Blk Rate Avg"),
    ("Subflow Packets",      "Subflow Fwd Pkts",           "Subflow Bwd Pkts"),
    ("Subflow Bytes",        "Subflow Fwd Byts",           "Subflow Bwd Byts"),
    ("Init_Win_bytes",       "Init Fwd Win Byts",          "Init Bwd Win Byts"),
]

EPS = 1e-8


def load_and_clean(csv_path, label_column, binary_benign=None):
    """Carica il CSV, pulisce inf/NaN, ritorna (df_pulito, y, raw_labels, class_names)."""
    if not os.path.exists(csv_path):
        if ROOT_DIR not in sys.path:
            sys.path.insert(0, ROOT_DIR)
        from dataset.ensure_dataset import ensure_dataset
        ensure_dataset(verify_hash=True)

    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    if label_column not in df.columns:
        raise ValueError(f"Colonna label '{label_column}' non trovata. Colonne: {list(df.columns)}")
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)

    raw_labels = df[label_column].astype(str).str.strip().values
    if binary_benign is not None:
        y = np.where(df[label_column].astype(str).str.strip().str.upper() == binary_benign.strip().upper(), 0, 1).astype(np.int64)
        class_names = [binary_benign, "OTHER"]
    else:
        class_names, y = np.unique(raw_labels, return_inverse=True)
        y = y.astype(np.int64)
        class_names = class_names.tolist()
    return df, y, raw_labels, class_names


def build_directional_layers(df, third="ratio"):
    pairs = DIRECTIONAL_PAIRS_2018
    missing_2018 = [c for _, f, b in DIRECTIONAL_PAIRS_2018 for c in (f, b) if c not in df.columns]
    if missing_2018:
        missing_2017 = [c for _, f, b in DIRECTIONAL_PAIRS_2017 for c in (f, b) if c not in df.columns]
        if not missing_2017:
            pairs = DIRECTIONAL_PAIRS_2017
        else:
            raise ValueError(f"Colonne direzionali mancanti nel dataset: {missing_2018}")

    fwd = df[[f for _, f, _ in pairs]].to_numpy(dtype=np.float32)
    bwd = df[[b for _, _, b in pairs]].to_numpy(dtype=np.float32)

    layers = {"fwd": fwd, "bwd": bwd}
    if third == "ratio":
        layers["ratio"] = fwd / (bwd + EPS)
    elif third == "sum":
        layers["sum"] = fwd + bwd
    elif third == "none":
        pass
    else:
        raise ValueError(f"--third non valido: {third}")
    return layers, pairs


def main(argv=None):
    default_csv = os.path.join(ROOT_DIR, "dataset", "CICIDS2018.csv")
    default_out = os.path.join(BASE_DIR, "output", "cicids_3d")

    parser = argparse.ArgumentParser(description="Fase 1: costruisce i layer direzionali CICIDS per DeepInsight-3D.")
    parser.add_argument("csv_path", nargs="?", default=default_csv, help="Percorso del CSV (default: dataset/CICIDS2018.csv)")
    parser.add_argument("--label-column", default="Label", help="Nome della colonna label (default: Label)")
    parser.add_argument("--binary-benign", default="Benign",
                        help="Label considerata benigna per codifica binaria 0/1 (default: Benign; 'none' per multiclasse)")
    parser.add_argument("--output-dir", default=default_out, help="Cartella di output")
    parser.add_argument("--third", default="ratio", choices=["ratio", "sum", "none"],
                        help="Terzo canale derivato (default: ratio)")
    args = parser.parse_args(argv)

    binary_benign = None if (args.binary_benign is None or args.binary_benign.lower() == "none") else args.binary_benign
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Caricamento {args.csv_path}...")
    df, y, raw_labels, class_names = load_and_clean(args.csv_path, args.label_column, binary_benign)
    print(f"Righe pulite: {len(df):,} | classi: {len(class_names)}")

    layers, pairs = build_directional_layers(df, third=args.third)
    print(f"Layer costruiti: {list(layers.keys())} | elementi per layer: {len(pairs)}")

    np.savez(os.path.join(args.output_dir, "layers.npz"), **layers)
    np.save(os.path.join(args.output_dir, "labels.npy"), y)
    np.save(os.path.join(args.output_dir, "raw_labels.npy"), raw_labels)
    with open(os.path.join(args.output_dir, "elements.txt"), "w") as f:
        f.write("\n".join(f"{name}\t{fwd}\t{bwd}" for name, fwd, bwd in pairs))
    with open(os.path.join(args.output_dir, "class_names.txt"), "w") as f:
        f.write("\n".join(f"{i}\t{name}" for i, name in enumerate(class_names)))

    print(f"Salvati layers.npz, labels.npy, raw_labels.npy, elements.txt in: {args.output_dir}")


if __name__ == "__main__":
    main()
