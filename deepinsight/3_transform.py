import os
import pickle
import numpy as np


def main():
    print("=== Phase 3: Image Transformation & Dataset Generation ===")

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    X_path = os.path.join(BASE_DIR, "data", "X_clean.npy")
    y_path = os.path.join(BASE_DIR, "data", "y_clean.npy")
    model_path = os.path.join(BASE_DIR, "models", "transformer.pkl")
    image_dir = os.path.join(BASE_DIR, "image")
    images_save_path = os.path.join(image_dir, "cicids_images.npy")
    labels_save_path = os.path.join(image_dir, "cicids_labels.npy")

    if not os.path.exists(X_path) or not os.path.exists(y_path) or not os.path.exists(model_path):
        raise FileNotFoundError(
            "Cleaned preprocessed data or fitted transformer model not found. Please run Phases 1 and 2 first."
        )

    # 1. Load preprocessed data and labels
    X_clean = np.load(X_path)
    y_clean = np.load(y_path)
    n_samples = X_clean.shape[0]
    print(f"Loaded dataset of shape: {X_clean.shape} (dtype: {X_clean.dtype})")

    # 2. Load serialized ImageTransformer model
    print(f"Loading fitted transformer model from {model_path}...")
    with open(model_path, "rb") as f:
        it = pickle.load(f)

    pixels = it.pixels

    # 3. Transform tabular samples to 2D image matrices via memmap in float32
    batch_size = 50000
    print(
        f"Transforming {n_samples:,} tabular samples to 2D image matrices "
        f"({pixels[0]}x{pixels[1]}) in batches of {batch_size:,} (float32)..."
    )
    os.makedirs(image_dir, exist_ok=True)

    images_memmap = np.lib.format.open_memmap(
        images_save_path, mode="w+", dtype=np.float32, shape=(n_samples, pixels[0], pixels[1])
    )

    for start_idx in range(0, n_samples, batch_size):
        end_idx = min(start_idx + batch_size, n_samples)
        images_memmap[start_idx:end_idx] = it.transform(
            X_clean[start_idx:end_idx], img_format="scalar"
        ).astype(np.float32)
        pct = (end_idx / n_samples) * 100
        print(f"  Processed {end_idx:,}/{n_samples:,} samples ({pct:.1f}%)")

    images_memmap.flush()
    print(f"Transformation complete. Generated image tensor shape: {images_memmap.shape} (float32)")

    # 4. Export binary labels
    np.save(labels_save_path, y_clean)

    print(f"Saved transformed images dataset to: {images_save_path}")
    print(f"Saved labels dataset to: {labels_save_path}")
    print("=== Phase 3: Completed successfully ===")


if __name__ == "__main__":
    main()
