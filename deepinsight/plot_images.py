"""Script opzionale di visualizzazione per DeepInsight (separato dalla pipeline di trasformazione).

Genera i file PNG campione per ciascuna tipologia a partire da cicids_images.npy gia' prodotto da 3_transform.py.
"""

import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull


def plot_feature_layout(it, feature_names, save_dir):
    """Plots the 2D PCA representation of network features and the pixel grid mapping."""
    coords = it.coords()
    xrot = it._xrot
    pixels = it.pixels

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    ax = axes[0]
    ax.scatter(xrot[:, 0], xrot[:, 1], color="crimson", s=60, edgecolors="black", alpha=0.8, zorder=3)
    for i, txt in enumerate(feature_names):
        if any(kw in txt for kw in ["Packets", "Pkts", "Duration", "Flag", "Length", "Len", "IAT", "Port", "Protocol"]):
            if i % 4 == 0:
                ax.annotate(txt, (xrot[i, 0], xrot[i, 1]), fontsize=7, alpha=0.9, weight="bold")
    if len(xrot) >= 3:
        hull = ConvexHull(xrot)
        for simplex in hull.simplices:
            ax.plot(xrot[simplex, 0], xrot[simplex, 1], "k--", alpha=0.5)
    ax.set_title("2D Projection of Network Feature Coordinates", fontsize=12)
    ax.set_xlabel("Dimension 1")
    ax.set_ylabel("Dimension 2")
    ax.grid(True, linestyle="--", alpha=0.5)

    ax = axes[1]
    ax.scatter(coords[:, 1], coords[:, 0], color="navy", s=60, edgecolors="black", alpha=0.8, zorder=3)
    for i, txt in enumerate(feature_names):
        if any(kw in txt for kw in ["Packets", "Pkts", "Duration", "Flag", "Length", "Len", "IAT", "Port", "Protocol"]):
            if i % 4 == 0:
                ax.annotate(txt, (coords[i, 1], coords[i, 0]), fontsize=7, alpha=0.9)
    ax.set_xlim(-1, pixels[1])
    ax.set_ylim(-1, pixels[0])
    ax.set_title(f"Discretized Feature Grid Mapping ({pixels[0]}x{pixels[1]})", fontsize=12)
    ax.set_xlabel("Pixel Column (Width)")
    ax.set_ylabel("Pixel Row (Height)")
    ax.grid(True, which="both", color="gray", linestyle=":", linewidth=0.5)

    plt.tight_layout()
    plot_path = os.path.join(save_dir, "cicids_feature_layout.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"Saved feature layout plot to: {plot_path}")


def plot_all_classes_and_grid(images, labels, save_dir):
    """Genera una singola immagine campione per ogni tipologia/classe, piu' la griglia comparativa."""
    attacks_dir = os.path.join(save_dir, "attacks")
    os.makedirs(attacks_dir, exist_ok=True)
    for old_file in os.listdir(attacks_dir):
        if old_file.endswith(".png"):
            os.remove(os.path.join(attacks_dir, old_file))

    unique_classes = np.unique(labels)
    n_classes = len(unique_classes)

    sample_imgs = {}
    print(f"Generating single flow image for {n_classes} classes: {list(unique_classes)}...")

    for cls in unique_classes:
        indices = np.where(labels == cls)[0]
        safe_name = str(cls).replace("/", "_").replace(" ", "_")

        subset_idx = indices[:min(len(indices), 2000)]
        subset_imgs = images[subset_idx]
        target_profile = np.mean(subset_imgs, axis=0)
        dists = np.linalg.norm((subset_imgs - target_profile).reshape(len(subset_idx), -1), axis=1)
        rep_global_idx = subset_idx[int(np.argmin(dists))]
        single_img = images[rep_global_idx]
        sample_imgs[cls] = single_img

        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(single_img, cmap="inferno", interpolation="nearest")
        ax.set_title(f"DeepInsight - {cls} Flow Image", fontsize=12, fontweight="bold")
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        plt.tight_layout()
        alone_path = os.path.join(save_dir, f"{safe_name.lower()}_alone.png")
        plt.savefig(alone_path, dpi=150)
        plt.close()
        print(f"  Saved {cls} flow image -> {alone_path}")

        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(single_img, cmap="inferno", interpolation="nearest")
        ax.axis("off")
        plt.tight_layout()
        clean_path = os.path.join(attacks_dir, f"{safe_name}.png")
        plt.savefig(clean_path, dpi=150, bbox_inches="tight", pad_inches=0)
        plt.close()

    fig, axes = plt.subplots(1, n_classes, figsize=(4.5 * n_classes, 4.5))
    if n_classes == 1:
        axes = [axes]
    for ax, cls in zip(axes, unique_classes):
        ax.imshow(sample_imgs[cls], cmap="inferno", interpolation="nearest")
        ax.set_title(f"{cls}", fontsize=12, fontweight="bold")
        ax.axis("off")
    plt.suptitle("DeepInsight - CICIDS2018 Single Flow Image per Typology", fontsize=14, y=1.02)
    plt.tight_layout()
    grid_path = os.path.join(save_dir, "all_attacks_grid.png")
    plt.savefig(grid_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved comparative grid to: {grid_path}")


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    image_dir = os.path.join(base_dir, "image")
    images_path = os.path.join(image_dir, "cicids_images.npy")
    raw_labels_path = os.path.join(base_dir, "data", "raw_labels.npy")
    y_path = os.path.join(base_dir, "data", "y_clean.npy")
    model_path = os.path.join(base_dir, "models", "transformer.pkl")
    features_path = os.path.join(base_dir, "data", "feature_names.txt")

    if os.path.exists(model_path) and os.path.exists(features_path):
        with open(model_path, "rb") as f:
            it = pickle.load(f)
        with open(features_path, "r") as f:
            feature_names = [line.strip() for line in f.readlines()]
        plot_feature_layout(it, feature_names, image_dir)

    images = np.load(images_path, mmap_mode="r")
    if os.path.exists(raw_labels_path):
        labels = np.load(raw_labels_path, allow_pickle=True)
    else:
        y = np.load(y_path)
        labels = np.where(y == 0, "Benign", "Attack")

    plot_all_classes_and_grid(images, labels, image_dir)


if __name__ == "__main__":
    main()
