"""Conversione di dataset tabulari in immagini RGB tramite Improved Gramian Angular Field (iGAF).

Ogni campione viene trasformato tramite FFT + 3 matrici GADF (R=fase, G=ampiezza, B=grezzo) in (H, W, 3) uint8.
Elabora a blocchi su memory-map per evitare picchi di RAM (>30 GB) su dataset da 200k+ campioni.

Uso:
    python3 igaf/igaf_transform.py
    scalene run -o profile_igaf.json igaf/igaf_transform.py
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


class IGAFImageEncoder:
    """Trasforma vettori di feature tabulari in immagini RGB iGAF."""

    def __init__(self, image_size=None):
        self.image_size = image_size
        size = 1.0 if image_size is None else image_size
        self._gadf = GramianAngularField(image_size=size, method="difference", sample_range=(0, 1))

    @staticmethod
    def _to_uint8_batch(mats):
        """Mappa linearmente ogni matrice di un batch (B, H, W) in [0, 255] uint8."""
        lo = mats.min(axis=(1, 2), keepdims=True)
        hi = mats.max(axis=(1, 2), keepdims=True)
        norm = (mats - lo) / (hi - lo + 1e-8)
        return (norm * 255).astype(np.uint8)

    def _gram(self, series_2d):
        return self._gadf.fit_transform(series_2d)

    def fit(self, X):
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        fft = np.fft.fft(X, axis=1)
        amplitude = np.abs(fft)
        phase = np.angle(fft)

        g_d = self._gram(X)
        g_m = self._gram(amplitude)
        g_p = self._gram(phase)

        n, h, w = g_d.shape
        images = np.empty((n, h, w, 3), dtype=np.uint8)
        images[:, :, :, 0] = self._to_uint8_batch(g_p)
        images[:, :, :, 1] = self._to_uint8_batch(g_m)
        images[:, :, :, 2] = self._to_uint8_batch(g_d)
        return images

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    @property
    def channel_names(self):
        return ["R=fase (G_P)", "G=ampiezza (G_M)", "B=dati grezzi (G_D)"]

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


def plot_class_samples(images, y, class_names, save_path):
    import matplotlib.pyplot as plt

    classes = np.unique(y)
    overall_mean = np.clip(np.mean(images.astype(np.float32), axis=0), 0, 255).astype(np.uint8)
    total_cols = len(classes) + 1
    fig, axes = plt.subplots(1, total_cols, figsize=(4 * total_cols, 4.5), squeeze=False)
    for cj, c in enumerate(classes):
        idx = np.where(y == c)[0][0]
        axes[0][cj].imshow(images[idx], origin="lower")
        axes[0][cj].set_title(class_names[c])
        axes[0][cj].axis("off")
    axes[0][len(classes)].imshow(overall_mean, origin="lower")
    axes[0][len(classes)].set_title("OVERALL (Media Dataset)")
    axes[0][len(classes)].axis("off")

    plt.suptitle("Immagini iGAF (RGB: R=fase, G=ampiezza, B=grezzo) per classe e Media Globale")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_dataset_overall(images, output_dir):
    import matplotlib.pyplot as plt

    overall_mean = np.clip(np.mean(images.astype(np.float32), axis=0), 0, 255).astype(np.uint8)
    np.save(os.path.join(output_dir, "dataset_overall_mean.npy"), overall_mean)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
    axes[0].imshow(overall_mean, origin="lower")
    axes[0].set_title("RGB Fuso (Tutto il Dataset)")
    axes[0].axis("off")
    channel_info = [
        ("Canale R: Fase (FFT)", 0, "Reds"),
        ("Canale G: Ampiezza (FFT)", 1, "Greens"),
        ("Canale B: Dati Grezzi", 2, "Blues"),
    ]
    for i, (title, ch_idx, cmap) in enumerate(channel_info):
        im = axes[i + 1].imshow(overall_mean[:, :, ch_idx], cmap=cmap, origin="lower")
        axes[i + 1].set_title(title)
        axes[i + 1].axis("off")
        plt.colorbar(im, ax=axes[i + 1], fraction=0.046, pad=0.04)

    plt.suptitle("iGAF: Immagine Unica Globale del Dataset (Media su tutti i flussi)", fontsize=13)
    plt.tight_layout()
    save_path = os.path.join(output_dir, "igaf_alone.png")
    plt.savefig(save_path, dpi=150)
    plt.close()


def run(csv_path, label_column, output_dir, binary_benign=None,
        image_size=None, batch_size=25000, do_plot=False):
    os.makedirs(output_dir, exist_ok=True)

    print(f"Caricamento {csv_path}...")
    X, y, raw_labels, feature_names, class_names = load_dataset(csv_path, label_column, binary_benign)
    n_samples, n_features = X.shape
    print(f"Dataset: {n_samples:,} campioni, {n_features} feature numeriche, {len(class_names)} classi")

    enc = IGAFImageEncoder(image_size=image_size)
    probe = enc.transform(X[:1])
    out_shape = (n_samples,) + probe.shape[1:]

    img_path = os.path.join(output_dir, "igaf_images.npy")
    images_mmap = np.lib.format.open_memmap(img_path, mode="w+", dtype=np.uint8, shape=out_shape)

    print(f"Trasformazione iGAF (shape={out_shape}, uint8) in batch da {batch_size:,}...")
    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        images_mmap[start:end] = enc.transform(X[start:end])
        print(f"  Processati {end:,}/{n_samples:,} campioni ({100.0 * end / n_samples:.1f}%)")
    images_mmap.flush()

    np.save(os.path.join(output_dir, "igaf_labels.npy"), y)
    np.save(os.path.join(output_dir, "raw_labels.npy"), raw_labels)
    with open(os.path.join(output_dir, "feature_names.txt"), "w") as f:
        f.write("\n".join(feature_names))
    with open(os.path.join(output_dir, "class_names.txt"), "w") as f:
        f.write("\n".join(f"{i}\t{name}" for i, name in enumerate(class_names)))
    enc.save(os.path.join(output_dir, "igaf_encoder.pkl"))

    if do_plot:
        plot_class_samples(images_mmap, y, class_names, os.path.join(output_dir, "igaf_all.png"))
        plot_dataset_overall(images_mmap, output_dir)

    print(f"Output salvati in: {output_dir}")
    return images_mmap, y


def main(argv=None):
    default_csv = os.path.join(ROOT_DIR, "dataset", "CICIDS2018.csv")
    default_out = os.path.join(BASE_DIR, "output", "cicids_igaf")

    parser = argparse.ArgumentParser(description="Converte un dataset tabulare CSV in immagini RGB iGAF.")
    parser.add_argument("csv_path", nargs="?", default=default_csv, help="Percorso del CSV di input")
    parser.add_argument("--label-column", default="Label", help="Nome della colonna label")
    parser.add_argument("--output-dir", default=default_out, help="Cartella per gli output generati")
    parser.add_argument("--binary-benign", default="Benign",
                        help="Label benigna per codifica binaria 0/1 (default: Benign; 'none' per multiclasse)")
    parser.add_argument("--image-size", type=float, default=None, help="Dimensione immagine (default: intera serie)")
    parser.add_argument("--batch-size", type=int, default=25000, help="Dimensione batch per memmap (default: 25000)")
    parser.add_argument("--plot", action="store_true", help="Genera anche i file PNG diagnostici")
    args = parser.parse_args(argv)

    binary_benign = None if (args.binary_benign is None or args.binary_benign.lower() == "none") else args.binary_benign
    image_size = int(args.image_size) if (args.image_size is not None and args.image_size >= 1) else args.image_size
    run(args.csv_path, args.label_column, args.output_dir,
        binary_benign=binary_benign, image_size=image_size,
        batch_size=args.batch_size, do_plot=args.plot)


if __name__ == "__main__":
    main()
