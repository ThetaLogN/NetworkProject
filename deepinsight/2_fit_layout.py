import os
import pickle
import numpy as np
from pyDeepInsight import ImageTransformer


def main():
    print("=== Phase 2: Feature Mapping & Bounding Box Layout Fitting ===")

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    X_path = os.path.join(BASE_DIR, "data", "X_clean.npy")
    model_dir = os.path.join(BASE_DIR, "models")
    model_save_path = os.path.join(model_dir, "transformer.pkl")

    if not os.path.exists(X_path):
        raise FileNotFoundError("Cleaned preprocessed data not found. Please run Phase 1 first.")

    # 1. Load data
    print(f"Loading cleaned dataset from {X_path}...")
    X_clean = np.load(X_path)

    # 2. Fit ImageTransformer (40x40 pixel resolution, deterministic seed)
    np.random.seed(42)
    grid_size = (40, 40)
    print(f"Fitting ImageTransformer with PCA & Quantile Binning onto a {grid_size} grid...")
    it = ImageTransformer(feature_extractor="pca", discretization="qtb", pixels=grid_size)
    it.fit(X_clean)
    print("Transformer layout fitted successfully.")

    # 3. Serialize and save fitted transformer
    os.makedirs(model_dir, exist_ok=True)
    with open(model_save_path, "wb") as f:
        pickle.dump(it, f)

    print(f"Fitted layout transformer serialized and saved to: {model_save_path}")
    print("=== Phase 2: Completed successfully ===")


if __name__ == "__main__":
    main()
