"""Genera le immagini PNG singole per ciascuna delle 6 macrocategorie su tutti i 4 algoritmi:
  - Benign, DOS, Bruteforce, Bot, Infiltration, Web attack

Questo script e' completamente separato dalle pipeline di codifica, cosi' non aggiunge
alcun overhead durante i benchmark o la profilazione con Scalene.

Uso:
    python3 plot_categories.py --dataset deepinsight
    python3 plot_categories.py --dataset deepinsight3d
    python3 plot_categories.py --dataset gaf
    python3 plot_categories.py --dataset igaf
    python3 plot_categories.py --dataset all
"""

import argparse
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))


def _load_raw_labels(candidate_paths, expected_len: int):
    for p in candidate_paths:
        if os.path.exists(p):
            arr = np.load(p, allow_pickle=True)
            if len(arr) == expected_len:
                return np.asarray(arr, dtype=str)
    csv_path = os.path.join(ROOT_DIR, "dataset", "CICIDS2018.csv")
    if os.path.exists(csv_path):
        arr = pd.read_csv(csv_path, usecols=["Label"])["Label"].astype(str).str.strip().values
        if len(arr) == expected_len:
            return arr
    raise FileNotFoundError("Impossibile trovare raw_labels corrispondenti alla lunghezza del tensore immagini.")


def _select_medoid(images_mmap, indices, max_subset=2000):
    """Seleziona l'indice del singolo flusso reale piu' rappresentativo (medoide) della categoria."""
    subset_idx = indices[:min(len(indices), max_subset)]
    subset = np.asarray(images_mmap[subset_idx], dtype=np.float32)
    mean_profile = np.mean(subset, axis=0)
    dists = np.linalg.norm((subset - mean_profile).reshape(len(subset_idx), -1), axis=1)
    return int(subset_idx[int(np.argmin(dists))])


def _prepare_dirs(save_dir: str):
    attacks_dir = os.path.join(save_dir, "attacks")
    os.makedirs(attacks_dir, exist_ok=True)
    for old_f in os.listdir(attacks_dir):
        if old_f.endswith(".png"):
            os.remove(os.path.join(attacks_dir, old_f))
    return attacks_dir


def plot_for_algorithm(alg: str):
    alg = alg.lower().replace("-", "")

    if alg == "deepinsight":
        img_path = os.path.join(ROOT_DIR, "deepinsight", "image", "cicids_images.npy")
        raw_candidates = [os.path.join(ROOT_DIR, "deepinsight", "data", "raw_labels.npy")]
        save_dir = os.path.join(ROOT_DIR, "deepinsight", "image")
    elif alg in ["deepinsight3d", "di3d"]:
        alg = "deepinsight3d"
        img_path = os.path.join(ROOT_DIR, "deepInsight-3D", "output", "cicids_3d", "rgb.npy")
        raw_candidates = [
            os.path.join(ROOT_DIR, "deepInsight-3D", "output", "cicids_3d", "raw_labels.npy"),
            os.path.join(ROOT_DIR, "deepinsight", "data", "raw_labels.npy"),
        ]
        save_dir = os.path.join(ROOT_DIR, "deepInsight-3D", "image")
    elif alg == "gaf":
        img_path = os.path.join(ROOT_DIR, "gaf", "output", "cicids", "gaf_images.npy")
        raw_candidates = [
            os.path.join(ROOT_DIR, "gaf", "output", "cicids", "raw_labels.npy"),
            os.path.join(ROOT_DIR, "deepinsight", "data", "raw_labels.npy"),
        ]
        save_dir = os.path.join(ROOT_DIR, "gaf", "image")
    elif alg == "igaf":
        img_path = os.path.join(ROOT_DIR, "igaf", "output", "cicids_igaf", "igaf_images.npy")
        raw_candidates = [
            os.path.join(ROOT_DIR, "igaf", "output", "cicids_igaf", "raw_labels.npy"),
            os.path.join(ROOT_DIR, "deepinsight", "data", "raw_labels.npy"),
        ]
        save_dir = os.path.join(ROOT_DIR, "igaf", "image")
    else:
        raise ValueError(f"Algoritmo non supportato: {alg}")

    if not os.path.exists(img_path):
        raise FileNotFoundError(
            f"Tensore immagini non trovato in {img_path}.\n"
            f"Esegui prima: python3 run_experiments.py encode --dataset {alg}"
        )

    images = np.load(img_path, mmap_mode="r")
    labels = _load_raw_labels(raw_candidates, len(images))
    unique_classes = np.unique(labels)
    n_classes = len(unique_classes)
    attacks_dir = _prepare_dirs(save_dir)

    print(f"\n[{alg.upper()}] Generazione immagini per {n_classes} categorie in {save_dir} ...")
    samples = {}

    for cls in unique_classes:
        indices = np.where(labels == cls)[0]
        rep_idx = _select_medoid(images, indices)
        sample = np.array(images[rep_idx])
        samples[cls] = sample
        safe = str(cls).replace("/", "_").replace(" ", "_")

        if alg == "deepinsight":
            fig, ax = plt.subplots(figsize=(6, 5))
            im = ax.imshow(sample, cmap="inferno", interpolation="nearest")
            ax.set_title(f"DeepInsight - {cls}", fontsize=12, fontweight="bold")
            ax.axis("off")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f"{safe.lower()}_alone.png"), dpi=150)
            plt.close()

            fig, ax = plt.subplots(figsize=(4, 4))
            ax.imshow(sample, cmap="inferno", interpolation="nearest")
            ax.axis("off")
            plt.tight_layout()
            plt.savefig(os.path.join(attacks_dir, f"{safe}.png"), dpi=150, bbox_inches="tight", pad_inches=0)
            plt.close()

        elif alg in ["deepinsight3d", "igaf"]:
            title_prefix = "DeepInsight-3D (RGB)" if alg == "deepinsight3d" else "iGAF (RGB)"
            origin = "upper" if alg == "deepinsight3d" else "lower"
            interp = "nearest" if alg == "deepinsight3d" else "bilinear"

            fig, ax = plt.subplots(figsize=(5.5, 5))
            ax.imshow(sample, origin=origin, interpolation=interp)
            ax.set_title(f"{title_prefix} - {cls}", fontsize=12, fontweight="bold")
            ax.axis("off")
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f"{safe.lower()}_alone.png"), dpi=150)
            plt.close()

            fig, ax = plt.subplots(figsize=(4, 4))
            ax.imshow(sample, origin=origin, interpolation=interp)
            ax.axis("off")
            plt.tight_layout()
            plt.savefig(os.path.join(attacks_dir, f"{safe}.png"), dpi=150, bbox_inches="tight", pad_inches=0)
            plt.close()

        elif alg == "gaf":
            # sample shape: (2, H, W) -> GASF (canale 0) e GADF (canale 1) oppure (H, W)
            if sample.ndim == 3 and sample.shape[0] == 2:
                fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
                for ci, ch_label in enumerate(["GASF (Summation)", "GADF (Difference)"]):
                    im = axes[ci].imshow(sample[ci], cmap="rainbow", origin="lower")
                    axes[ci].set_title(f"{cls} - {ch_label}", fontsize=11, fontweight="bold")
                    axes[ci].axis("off")
                    plt.colorbar(im, ax=axes[ci], fraction=0.046, pad=0.04)
                plt.tight_layout()
                plt.savefig(os.path.join(save_dir, f"{safe.lower()}_alone.png"), dpi=150)
                plt.close()

                for ci, suffix in enumerate(["GASF", "GADF"]):
                    fig, ax = plt.subplots(figsize=(4, 4))
                    ax.imshow(sample[ci], cmap="rainbow", origin="lower")
                    ax.axis("off")
                    plt.tight_layout()
                    plt.savefig(
                        os.path.join(attacks_dir, f"{safe}_{suffix}.png"),
                        dpi=150, bbox_inches="tight", pad_inches=0
                    )
                    plt.close()
            else:
                mat = sample[0] if sample.ndim == 3 else sample
                fig, ax = plt.subplots(figsize=(5.5, 5))
                im = ax.imshow(mat, cmap="rainbow", origin="lower")
                ax.set_title(f"GAF - {cls}", fontsize=12, fontweight="bold")
                ax.axis("off")
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                plt.tight_layout()
                plt.savefig(os.path.join(save_dir, f"{safe.lower()}_alone.png"), dpi=150)
                plt.close()

        print(f"  Salvata categoria: {cls}")

    # Griglia comparativa di tutte le 6 categorie
    if alg == "gaf" and next(iter(samples.values())).ndim == 3 and next(iter(samples.values())).shape[0] == 2:
        fig, axes = plt.subplots(2, n_classes, figsize=(4 * n_classes, 8), squeeze=False)
        for j, cls in enumerate(unique_classes):
            axes[0][j].imshow(samples[cls][0], cmap="rainbow", origin="lower")
            axes[0][j].set_title(f"{cls}\n(GASF)", fontsize=11, fontweight="bold")
            axes[0][j].axis("off")
            axes[1][j].imshow(samples[cls][1], cmap="rainbow", origin="lower")
            axes[1][j].set_title(f"{cls}\n(GADF)", fontsize=11, fontweight="bold")
            axes[1][j].axis("off")
        plt.suptitle("GAF - CICIDS2018 Single Flow Image per Category", fontsize=14, y=1.01)
    else:
        fig, axes = plt.subplots(1, n_classes, figsize=(4.2 * n_classes, 4.2))
        if n_classes == 1:
            axes = [axes]
        for ax, cls in zip(axes, unique_classes):
            if alg == "deepinsight":
                ax.imshow(samples[cls], cmap="inferno", interpolation="nearest")
            elif alg == "deepinsight3d":
                ax.imshow(samples[cls], origin="upper", interpolation="nearest")
            else:
                ax.imshow(samples[cls], origin="lower")
            ax.set_title(f"{cls}", fontsize=12, fontweight="bold")
            ax.axis("off")
        plt.suptitle(f"{alg.upper()} - CICIDS2018 Single Flow Image per Category", fontsize=14, y=1.02)

    plt.tight_layout()
    grid_path = os.path.join(save_dir, "all_attacks_grid.png")
    plt.savefig(grid_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Griglia comparativa salvata in: {grid_path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Genera i PNG per ciascuna delle 6 categorie di traffico.")
    parser.add_argument("--dataset", default="all",
                        choices=["deepinsight", "deepinsight3d", "gaf", "igaf", "all"],
                        help="Algoritmo di cui generare le immagini per categoria")
    args = parser.parse_args(argv)

    targets = ["deepinsight", "deepinsight3d", "gaf", "igaf"] if args.dataset == "all" else [args.dataset]
    for alg in targets:
        plot_for_algorithm(alg)


if __name__ == "__main__":
    main()
