"""DeepInsight-3D: core generico per convertire dati multi-layer in immagini multi-canale."""

import argparse
import os
import pickle

import numpy as np
from pyDeepInsight import ImageTransformer
from sklearn.preprocessing import MinMaxScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class DeepInsight3D:
    """Converte una lista di layer allineati in un volume immagine multi-canale."""

    def __init__(self, pixels=(40, 40), feature_extractor="kpca",
                 discretization="qtb", dominant=0, log_transform=True):
        self.pixels = pixels
        self.feature_extractor = feature_extractor
        self.discretization = discretization
        self.dominant = dominant
        self.log_transform = log_transform
        self._it = ImageTransformer(feature_extractor=feature_extractor,
                                    discretization=discretization, pixels=pixels)
        self._scalers = None
        self._n_layers = None
        self._n_elements = None

    def _prep(self, layer):
        if self.log_transform:
            return np.log1p(np.clip(layer, 0, None))
        return layer

    @staticmethod
    def _check_layers(layers):
        if len(layers) == 0:
            raise ValueError("Serve almeno un layer.")
        shapes = [np.asarray(l).shape for l in layers]
        if len({s for s in shapes}) != 1:
            raise ValueError(f"Tutti i layer devono avere la stessa shape (n, d); ricevute: {shapes}")
        if len(shapes[0]) != 2:
            raise ValueError(f"Ogni layer deve essere 2D (n_campioni, n_elementi); ricevuto {shapes[0]}")
        return [np.asarray(l, dtype=np.float64) for l in layers]

    def fit(self, layers):
        np.random.seed(42)
        layers = self._check_layers(layers)
        self._n_layers = len(layers)
        self._n_elements = layers[0].shape[1]
        if not 0 <= self.dominant < self._n_layers:
            raise ValueError(f"dominant={self.dominant} fuori range [0, {self._n_layers}).")

        self._scalers = [MinMaxScaler().fit(self._prep(l)) for l in layers]
        dom = layers[self.dominant]
        dominant_norm = self._scalers[self.dominant].transform(self._prep(dom))
        self._it.fit(dominant_norm)
        return self

    def transform(self, layers):
        layers = self._check_layers(layers)
        if self._scalers is None:
            raise RuntimeError("Chiamare fit prima di transform.")
        if len(layers) != self._n_layers:
            raise ValueError(f"Attesi {self._n_layers} layer, ricevuti {len(layers)}.")
        if layers[0].shape[1] != self._n_elements:
            raise ValueError(f"Attesi {self._n_elements} elementi per layer.")

        channels = []
        for scaler, layer in zip(self._scalers, layers):
            layer_norm = np.clip(scaler.transform(self._prep(layer)), 0, 1)
            channels.append(self._it.transform(layer_norm, img_format="scalar"))
        return np.stack(channels, axis=1).astype(np.float32)

    def fit_transform(self, layers):
        return self.fit(layers).transform(layers)

    @staticmethod
    def to_rgb(volume):
        if volume.shape[1] != 3:
            raise ValueError("to_rgb richiede esattamente 3 canali.")
        rgb = np.moveaxis(volume, 1, -1)
        return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)


def plot_channel_samples(volume, y, channel_names, save_path, class_names=None):
    import matplotlib.pyplot as plt

    classes = np.unique(y)
    n_ch = volume.shape[1]
    overall_mean = np.mean(volume, axis=0)
    per_ch = volume.reshape(volume.shape[0], n_ch, -1).sum(axis=2)
    min_activation = per_ch.min(axis=1)
    rep_idx = {c: np.where(y == c)[0][np.argmax(min_activation[y == c])] for c in classes}
    total_cols = len(classes) + 1
    fig, axes = plt.subplots(n_ch, total_cols, figsize=(4 * total_cols, 4 * n_ch), squeeze=False)
    for ci in range(n_ch):
        for cj, c in enumerate(classes):
            idx = rep_idx[c]
            ax = axes[ci][cj]
            ax.imshow(volume[idx, ci], cmap="inferno", interpolation="nearest")
            cls = class_names[c] if class_names is not None else f"classe {c}"
            ax.set_title(f"{cls} — {channel_names[ci]}")
            ax.axis("off")
        ax_ov = axes[ci][len(classes)]
        ax_ov.imshow(overall_mean[ci], cmap="inferno", interpolation="nearest")
        ax_ov.set_title(f"OVERALL (Media) — {channel_names[ci]}")
        ax_ov.axis("off")

    plt.suptitle("DeepInsight-3D: canali per classe e media globale")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_dataset_overall(volume, channel_names, output_dir):
    import matplotlib.pyplot as plt

    n_ch = volume.shape[1]
    overall_mean = np.mean(volume, axis=0)
    np.save(os.path.join(output_dir, "dataset_overall_volume_mean.npy"), overall_mean)

    if n_ch == 3:
        rgb_mean = DeepInsight3D.to_rgb(overall_mean[None, ...])[0]
        np.save(os.path.join(output_dir, "dataset_overall_rgb_mean.npy"), rgb_mean)
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        for i in range(3):
            im = axes[i].imshow(overall_mean[i], cmap="inferno", interpolation="nearest")
            axes[i].set_title(f"Canale {i+1}: {channel_names[i]}")
            axes[i].axis("off")
            plt.colorbar(im, ax=axes[i], fraction=0.046, pad=0.04)
        axes[3].imshow(rgb_mean)
        axes[3].set_title("Composito RGB (Tutto il Dataset)")
        axes[3].axis("off")
    else:
        fig, axes = plt.subplots(1, n_ch, figsize=(4 * n_ch, 4))
        if n_ch == 1:
            axes = [axes]
        for i in range(n_ch):
            im = axes[i].imshow(overall_mean[i], cmap="inferno", interpolation="nearest")
            axes[i].set_title(f"{channel_names[i]} (Media Globale)")
            axes[i].axis("off")
            plt.colorbar(im, ax=axes[i], fraction=0.046, pad=0.04)

    plt.suptitle("DeepInsight-3D: Immagine Unica Globale del Dataset (Media)", fontsize=14)
    plt.tight_layout()
    save_path = os.path.join(output_dir, "deepinsight3d_alone.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Salvata immagine unica dataset in: {save_path}")


def main(argv=None):
    default_out = os.path.join(BASE_DIR, "output", "cicids_3d")
    default_npz = os.path.join(default_out, "layers.npz")

    parser = argparse.ArgumentParser(description="DeepInsight-3D: da layer allineati (.npz) a volume immagine.")
    parser.add_argument("layers_npz", nargs="?", default=default_npz, help="File .npz con i layer")
    parser.add_argument("--labels", default=None, help="File .npy con le label")
    parser.add_argument("--output-dir", default=default_out, help="Cartella di output")
    parser.add_argument("--pixels", type=int, default=40, help="Lato immagine (default: 40)")
    parser.add_argument("--feature-extractor", default="kpca", choices=["tsne", "pca", "kpca"])
    parser.add_argument("--discretization", default="qtb", choices=["bin", "qtb"])
    parser.add_argument("--dominant", type=int, default=0, help="Indice layer dominante (default: 0)")
    parser.add_argument("--batch-size", type=int, default=50000, help="Dimensione batch per trasformazione memmap")
    parser.add_argument("--plot", action="store_true", help="Genera anche i grafici PNG diagnostici")
    args = parser.parse_args(argv)

    os.makedirs(args.output_dir, exist_ok=True)

    npz = np.load(args.layers_npz)
    channel_names = list(npz.keys())
    layers = [npz[k] for k in channel_names]
    n_samples = layers[0].shape[0]
    n_ch = len(layers)
    print(f"Caricati {n_ch} layer da {args.layers_npz}: {channel_names} (shape={layers[0].shape})")

    di3d = DeepInsight3D(
        pixels=(args.pixels, args.pixels),
        feature_extractor=args.feature_extractor,
        discretization=args.discretization,
        dominant=args.dominant,
    )
    print(f"Fit del layout sul layer dominante '{channel_names[args.dominant]}'...")
    di3d.fit(layers)
    di3d.save(os.path.join(args.output_dir, "transformer3d.pkl"))

    vol_path = os.path.join(args.output_dir, "volume.npy")
    vol_mmap = np.lib.format.open_memmap(
        vol_path, mode="w+", dtype=np.float32, shape=(n_samples, n_ch, args.pixels, args.pixels)
    )
    rgb_mmap = None
    if n_ch == 3:
        rgb_path = os.path.join(args.output_dir, "rgb.npy")
        rgb_mmap = np.lib.format.open_memmap(
            rgb_path, mode="w+", dtype=np.uint8, shape=(n_samples, args.pixels, args.pixels, 3)
        )

    print(f"Trasformazione di {n_samples:,} campioni in batch da {args.batch_size:,}...")
    for start in range(0, n_samples, args.batch_size):
        end = min(start + args.batch_size, n_samples)
        batch_layers = [l[start:end] for l in layers]
        batch_vol = di3d.transform(batch_layers)
        vol_mmap[start:end] = batch_vol
        if rgb_mmap is not None:
            rgb_mmap[start:end] = DeepInsight3D.to_rgb(batch_vol)
        print(f"  Processati {end:,}/{n_samples:,} campioni ({100.0 * end / n_samples:.1f}%)")

    vol_mmap.flush()
    if rgb_mmap is not None:
        rgb_mmap.flush()
        print(f"Immagine RGB salvata: {rgb_mmap.shape}")

    if args.plot:
        plot_dataset_overall(vol_mmap, channel_names, args.output_dir)
        labels_path = args.labels or os.path.join(os.path.dirname(args.layers_npz), "labels.npy")
        if os.path.exists(labels_path):
            y = np.load(labels_path)
            plot_channel_samples(vol_mmap, y, channel_names, os.path.join(args.output_dir, "deepinsight3d_all.png"))

    print(f"Output salvati in: {args.output_dir}")


if __name__ == "__main__":
    main()
