"""Conversione di dataset tabulari in immagini tramite Gramian Angular Field (GAF).

Supporta GASF (summation), GADF (difference) o entrambi impilati come 2 canali (N, 2, H, W).
Elabora a blocchi su memory-map per mantenere basso il consumo di RAM anche su 200k+ campioni.

Uso:
    python3 gaf/gaf_transform.py
    scalene run -o profile_gaf.json gaf/gaf_transform.py
"""

import argparse
import os
import pickle
import sys

import numpy as np
import pandas as pd
from pyts.image import GramianAngularField

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)


class GAFImageEncoder:
    """Trasforma vettori di feature tabulari in immagini GAF."""

    _METHODS = {
        "summation": ["summation"],
        "difference": ["difference"],
        "both": ["summation", "difference"],
    }

    def __init__(self, method="both", image_size=40, sample_range=(-1, 1)):
        if method not in self._METHODS:
            raise ValueError(f"method deve essere uno di {list(self._METHODS)}, ricevuto '{method}'")
        self.method = method
        self.image_size = image_size
        self.sample_range = sample_range
        self._encoders = [
            GramianAngularField(image_size=image_size, method=m, sample_range=sample_range)
            for m in self._METHODS[method]
        ]

    def fit(self, X):
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        channels = [enc.fit_transform(X).astype(np.float32) for enc in self._encoders]
        if len(channels) == 1:
            return channels[0]
        return np.stack(channels, axis=1)

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    @property
    def channel_names(self):
        return self._METHODS[self.method]

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)


def load_dataset(csv_path, label_column, binary_benign=None):
    """Carica un CSV e ritorna (X, y, raw_labels, feature_names, class_names)."""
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
    features = df.drop(columns=[label_column]).select_dtypes(include=[np.number])
    if features.shape[1] == 0:
        raise ValueError("Nessuna colonna numerica trovata nel dataset.")

    if binary_benign is not None:
        y = np.where(df[label_column].astype(str).str.strip().str.upper() == binary_benign.strip().upper(), 0, 1).astype(np.int64)
        class_names = [binary_benign, "OTHER"]
    else:
        class_names, y = np.unique(raw_labels, return_inverse=True)
        y = y.astype(np.int64)
        class_names = class_names.tolist()

    return features.values, y, raw_labels, features.columns.tolist(), class_names


def plot_class_samples(images, y, class_names, channel_names, save_path):
    import matplotlib.pyplot as plt

    classes = np.unique(y)
    images_4d = images[:, None, :, :] if images.ndim == 3 else images
    ch_names = [channel_names[0] if channel_names else "gaf"] if images.ndim == 3 else channel_names
    n_ch = images_4d.shape[1]
    overall_mean = np.mean(images_4d, axis=0)

    total_cols = len(classes) + 1
    fig, axes = plt.subplots(n_ch, total_cols, figsize=(4 * total_cols, 4 * n_ch), squeeze=False)
    for ci in range(n_ch):
        for cj, c in enumerate(classes):
            idx = np.where(y == c)[0][0]
            axes[ci][cj].imshow(images_4d[idx, ci], cmap="rainbow", origin="lower")
            axes[ci][cj].set_title(f"{class_names[c]} — {ch_names[ci]}")
            axes[ci][cj].axis("off")
        axes[ci][len(classes)].imshow(overall_mean[ci], cmap="rainbow", origin="lower")
        axes[ci][len(classes)].set_title(f"OVERALL (Media) — {ch_names[ci]}")
        axes[ci][len(classes)].axis("off")

    plt.suptitle("Immagini GAF per classe e Media Globale Dataset")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_dataset_overall(images, channel_names, output_dir):
    import matplotlib.pyplot as plt

    images_4d = images[:, None, :, :] if images.ndim == 3 else images
    ch_names = [channel_names[0] if channel_names else "gaf"] if images.ndim == 3 else channel_names
    n_ch = images_4d.shape[1]
    overall_mean = np.mean(images_4d, axis=0)
    np.save(os.path.join(output_dir, "dataset_overall_mean.npy"), overall_mean)

    fig, axes = plt.subplots(1, n_ch, figsize=(5 * n_ch, 4.5), squeeze=False)
    for ci in range(n_ch):
        im = axes[0][ci].imshow(overall_mean[ci], cmap="rainbow", origin="lower")
        axes[0][ci].set_title(f"GAF Media Globale — {ch_names[ci]}")
        axes[0][ci].axis("off")
        plt.colorbar(im, ax=axes[0][ci], fraction=0.046, pad=0.04)

    plt.suptitle("GAF: Immagine Unica Globale del Dataset (Media su tutti i flussi)", fontsize=13)
    plt.tight_layout()
    save_path = os.path.join(output_dir, "gaf_alone.png")
    plt.savefig(save_path, dpi=150)
    plt.close()


def run(csv_path, label_column, output_dir, binary_benign=None,
        method="both", image_size=40, batch_size=25000, do_plot=False):
    os.makedirs(output_dir, exist_ok=True)

    print(f"Caricamento {csv_path}...")
    X, y, raw_labels, feature_names, class_names = load_dataset(csv_path, label_column, binary_benign)
    n_samples, n_features = X.shape
    print(f"Dataset: {n_samples:,} campioni, {n_features} feature numeriche, {len(class_names)} classi")

    enc = GAFImageEncoder(method=method, image_size=image_size)
    # Probe shape on 1 sample to allocate exact memmap
    probe = enc.transform(X[:1])
    out_shape = (n_samples,) + probe.shape[1:]

    img_path = os.path.join(output_dir, "gaf_images.npy")
    images_mmap = np.lib.format.open_memmap(img_path, mode="w+", dtype=np.float32, shape=out_shape)

    print(f"Trasformazione GAF (method={method}, shape={out_shape}) in batch da {batch_size:,}...")
    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        images_mmap[start:end] = enc.transform(X[start:end])
        print(f"  Processati {end:,}/{n_samples:,} campioni ({100.0 * end / n_samples:.1f}%)")
    images_mmap.flush()

    np.save(os.path.join(output_dir, "gaf_labels.npy"), y)
    np.save(os.path.join(output_dir, "raw_labels.npy"), raw_labels)
    with open(os.path.join(output_dir, "feature_names.txt"), "w") as f:
        f.write("\n".join(feature_names))
    with open(os.path.join(output_dir, "class_names.txt"), "w") as f:
        f.write("\n".join(f"{i}\t{name}" for i, name in enumerate(class_names)))
    enc.save(os.path.join(output_dir, "gaf_encoder.pkl"))

    if do_plot:
        plot_class_samples(images_mmap, y, class_names, enc.channel_names, os.path.join(output_dir, "gaf_all.png"))
        plot_dataset_overall(images_mmap, enc.channel_names, output_dir)

    print(f"Output salvati in: {output_dir}")
    return images_mmap, y


def main(argv=None):
    default_csv = os.path.join(ROOT_DIR, "dataset", "CICIDS2018.csv")
    default_out = os.path.join(BASE_DIR, "output", "cicids")

    parser = argparse.ArgumentParser(description="Converte un dataset tabulare CSV in immagini GAF.")
    parser.add_argument("csv_path", nargs="?", default=default_csv, help="Percorso del CSV di input")
    parser.add_argument("--label-column", default="Label", help="Nome della colonna label")
    parser.add_argument("--output-dir", default=default_out, help="Cartella per gli output generati")
    parser.add_argument("--binary-benign", default="Benign",
                        help="Label benigna per codifica binaria 0/1 (default: Benign; 'none' per multiclasse)")
    parser.add_argument("--method", default="both", choices=["summation", "difference", "both"])
    parser.add_argument("--image-size", type=float, default=40, help="Dimensione immagine (default: 40)")
    parser.add_argument("--batch-size", type=int, default=25000, help="Dimensione batch per memmap (default: 25000)")
    parser.add_argument("--plot", action="store_true", help="Genera anche i file PNG diagnostici")
    args = parser.parse_args(argv)

    binary_benign = None if (args.binary_benign is None or args.binary_benign.lower() == "none") else args.binary_benign
    image_size = int(args.image_size) if args.image_size >= 1 else args.image_size
    run(args.csv_path, args.label_column, args.output_dir,
        binary_benign=binary_benign, method=args.method,
        image_size=image_size, batch_size=args.batch_size, do_plot=args.plot)


if __name__ == "__main__":
    main()
