import os
import pickle
import numpy as np
import matplotlib.pyplot as plt

def plot_sample_images(images, y, save_dir, class_names, overall_mean=None):
    """Plots and saves example generated network images for normal vs. attack traffic,
    as well as the overall dataset mean image."""
    # Find indices for Benign and Attack
    idx_benign = np.where(y == 0)[0][0]
    idx_attack = np.where(y == 1)[0][0]
    if overall_mean is None:
        overall_mean = np.mean(images, axis=0)
    
    # 1. Comparison plot (Benign, Attack, Dataset Overall Mean)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].imshow(images[idx_benign], cmap='inferno', interpolation='nearest')
    axes[0].set_title(f"Normal Flow Image (Class: {class_names[0]})")
    axes[0].axis('off')
    
    axes[1].imshow(images[idx_attack], cmap='inferno', interpolation='nearest')
    axes[1].set_title(f"Intrusion/Attack Flow Image (Class: {class_names[1]})")
    axes[1].axis('off')

    axes[2].imshow(overall_mean, cmap='inferno', interpolation='nearest')
    axes[2].set_title("Overall Dataset Mean Image (All Flows)")
    axes[2].axis('off')
    
    plt.suptitle("DeepInsight Transformed CICIDS2018 Flow Images", fontsize=14)
    plt.tight_layout()
    plot_path = os.path.join(save_dir, "cicids_deepinsight_all.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"Saved sample transformed images plot to: {plot_path}")

    # 2. Standalone single dataset overall mean image
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(overall_mean, cmap='inferno', interpolation='nearest')
    ax.set_title("CICIDS2018 - Overall Dataset Mean Image (All Flows)")
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    single_plot_path = os.path.join(save_dir, "cicids_deepinsight_alone.png")
    plt.savefig(single_plot_path, dpi=150)
    plt.close()
    print(f"Saved dataset overall mean image to: {single_plot_path}")

    # 3. Export overall mean as .npy
    overall_npy_path = os.path.join(save_dir, "cicids_dataset_overall_mean.npy")
    np.save(overall_npy_path, overall_mean)
    print(f"Saved dataset overall mean array to: {overall_npy_path}")


def plot_attack_only(images, y, save_dir, attack_name="Bot"):
    """Salva una singola immagine standalone contenente solo il flusso di attacco (e la sua media)."""
    # Trova gli indici dei campioni di attacco (y == 1); se non ci sono, usa tutti i campioni
    attack_indices = np.where(y == 1)[0]
    if len(attack_indices) == 0:
        attack_indices = np.arange(len(images))
    
    # 1. Singolo flusso di attacco
    idx_attack = attack_indices[0]
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(images[idx_attack], cmap='inferno', interpolation='nearest')
    ax.set_title(f"DeepInsight - {attack_name} Flow Image", fontsize=12, fontweight='bold')
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    attack_plot_path = os.path.join(save_dir, f"{attack_name.lower()}_alone.png")
    plt.savefig(attack_plot_path, dpi=150)
    plt.close()
    print(f"Saved attack flow image to: {attack_plot_path}")

    # 2. Immagine media calcolata solo sui flussi di questo attacco
    attack_mean = np.mean(images[attack_indices], axis=0)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(attack_mean, cmap='inferno', interpolation='nearest')
    ax.set_title(f"DeepInsight - {attack_name} Mean Image (n={len(attack_indices):,})", fontsize=12, fontweight='bold')
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    attack_mean_path = os.path.join(save_dir, f"{attack_name.lower()}_mean.png")
    plt.savefig(attack_mean_path, dpi=150)
    plt.close()
    print(f"Saved attack mean image to: {attack_mean_path}")



def plot_all_classes_and_grid(images, labels, save_dir):
    """Genera le immagini standalone e medie per ogni classe/attacco, piu' la griglia all_attacks_grid.png."""
    attacks_dir = os.path.join(save_dir, "attacks")
    os.makedirs(attacks_dir, exist_ok=True)
    
    unique_classes, counts = np.unique(labels, return_counts=True)
    n_classes = len(unique_classes)
    
    class_means = {}
    print(f"Generating attack-specific images for {n_classes} classes: {list(unique_classes)}...")
    
    for cls in unique_classes:
        indices = np.where(labels == cls)[0]
        safe_name = str(cls).replace("/", "_").replace(" ", "_")
        
        # Singolo flusso
        single_img = images[indices[0]]
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(single_img, cmap='inferno', interpolation='nearest')
        ax.set_title(f"DeepInsight - {cls} Flow Image", fontsize=12, fontweight='bold')
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{safe_name.lower()}_alone.png"), dpi=150)
        plt.close()

        # Immagine salvata in attacks/
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(single_img, cmap='inferno', interpolation='nearest')
        ax.axis('off')
        plt.tight_layout()
        plt.savefig(os.path.join(attacks_dir, f"{safe_name}.png"), dpi=150, bbox_inches='tight', pad_inches=0)
        plt.close()

        # Media per la classe (campionata fino a 20.000 campioni per velocità e stabilità di memoria)
        sample_subset = indices[:min(len(indices), 20000)]
        cls_mean = np.mean(images[sample_subset], axis=0)
        class_means[cls] = cls_mean
        
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(cls_mean, cmap='inferno', interpolation='nearest')
        ax.set_title(f"DeepInsight - {cls} Mean Image (n={len(indices):,})", fontsize=12, fontweight='bold')
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{safe_name.lower()}_mean.png"), dpi=150)
        plt.close()

    # Griglia comparativa di tutte le classi
    fig, axes = plt.subplots(1, n_classes, figsize=(5 * n_classes, 5))
    if n_classes == 1:
        axes = [axes]
    for ax, cls in zip(axes, unique_classes):
        im = ax.imshow(class_means[cls], cmap='inferno', interpolation='nearest')
        ax.set_title(f"{cls}\n(Mean Image)", fontsize=11, fontweight='bold')
        ax.axis('off')
    plt.suptitle("DeepInsight - CICIDS2018 Traffic Classes Comparison Grid", fontsize=14, y=1.02)
    plt.tight_layout()
    grid_path = os.path.join(save_dir, "all_attacks_grid.png")
    plt.savefig(grid_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved all classes comparative grid to: {grid_path}")


def main():
    print("=== Phase 3: Image Transformation & Dataset Generation ===")
    
    # Construct base directory of the script
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    
    # Paths relative to the script location
    X_path = os.path.join(BASE_DIR, "data", "X_clean.npy")
    y_path = os.path.join(BASE_DIR, "data", "y_clean.npy")
    raw_labels_path = os.path.join(BASE_DIR, "data", "raw_labels.npy")
    model_path = os.path.join(BASE_DIR, "models", "transformer.pkl")
    image_dir = os.path.join(BASE_DIR, "image")
    images_save_path = os.path.join(image_dir, "cicids_images.npy")
    labels_save_path = os.path.join(image_dir, "cicids_labels.npy")
    
    if not os.path.exists(X_path) or not os.path.exists(y_path) or not os.path.exists(model_path):
        raise FileNotFoundError("Cleaned preprocessed data or fitted transformer model not found. Please run Phases 1 and 2 first.")

    # 1. Load preprocessed data and labels
    X_clean = np.load(X_path)
    y_clean = np.load(y_path)
    n_samples = X_clean.shape[0]
    print(f"Loaded dataset of shape: {X_clean.shape} (dtype: {X_clean.dtype})")

    # 2. Load serialized ImageTransformer model
    print(f"Loading fitted transformer model from {model_path}...")
    with open(model_path, 'rb') as f:
        it = pickle.load(f)
        
    class_names = ["BENIGN", "ATTACK"]
    pixels = it.pixels

    # 3. Transform all tabular samples to 2D image matrices via memmap in float32
    # Writing in batches prevents Out-Of-Memory spikes and handles arbitrary dataset sizes smoothly
    batch_size = 50000
    print(f"Transforming {n_samples:,} tabular samples to 2D image matrices ({pixels[0]}x{pixels[1]}) in batches of {batch_size:,} (float32)...")
    os.makedirs(image_dir, exist_ok=True)
    
    images_memmap = np.lib.format.open_memmap(
        images_save_path, mode='w+', dtype=np.float32, shape=(n_samples, pixels[0], pixels[1])
    )
    
    overall_sum = np.zeros(pixels, dtype=np.float64)
    for start_idx in range(0, n_samples, batch_size):
        end_idx = min(start_idx + batch_size, n_samples)
        batch_transformed = it.transform(X_clean[start_idx:end_idx], img_format='scalar').astype(np.float32)
        images_memmap[start_idx:end_idx] = batch_transformed
        overall_sum += np.sum(batch_transformed, axis=0)
        pct = (end_idx / n_samples) * 100
        print(f"  Processed {end_idx:,}/{n_samples:,} samples ({pct:.1f}%)")

    images_memmap.flush()
    overall_mean = (overall_sum / n_samples).astype(np.float32)
    print(f"Transformation complete. Generated image tensor shape: {images_memmap.shape} (float32)")

    # 4. Plot and save sample traffic flows
    plot_sample_images(images_memmap, y_clean, image_dir, class_names, overall_mean=overall_mean)

    # 5. Plot attack-specific images and grid if raw labels are available
    if os.path.exists(raw_labels_path):
        raw_labels = np.load(raw_labels_path, allow_pickle=True)
        plot_all_classes_and_grid(images_memmap, raw_labels, image_dir)
    else:
        labels_mapped = np.where(y_clean == 0, "Benign", "Attack")
        plot_all_classes_and_grid(images_memmap, labels_mapped, image_dir)

    # 6. Export labels as NumPy .npy file
    np.save(labels_save_path, y_clean)
    
    print(f"Saved transformed images dataset to: {images_save_path}")
    print(f"Saved labels dataset to: {labels_save_path}")
    print("=== Phase 3: Completed successfully ===")

if __name__ == "__main__":
    main()
