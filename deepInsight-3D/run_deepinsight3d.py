"""Pipeline completa di DeepInsight-3D (analoga a deepinsight/deepinsight.py):
  1. Estrazione layer direzionali fwd / bwd / ratio (prepare_cicids_channels.py)
  2. Fit layout condiviso (kpca + qtb) e trasformazione in immagini RGB 40x40 (deepinsight3d.py)

Utilizzo:
    python3 deepInsight-3D/run_deepinsight3d.py

Profilazione con Scalene:
    scalene run -o profile_di3d.json deepInsight-3D/run_deepinsight3d.py
"""

import os
import sys
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import prepare_cicids_channels
import deepinsight3d


def main():
    print("=" * 65)
    print("   AVVIO PIPELINE COMPLETA DEEPINSIGHT-3D (Fasi 1 e 2)")
    print("=" * 65)
    t_start = time.time()

    print("\n>>> FASE 1: Costruzione layer direzionali (fwd, bwd, ratio)...")
    t0 = time.time()
    prepare_cicids_channels.main([])
    print(f">>> Fase 1 completata in {time.time() - t0:.2f}s.\n")

    print(">>> FASE 2: Fit Layout Condiviso & Trasformazione RGB...")
    t1 = time.time()
    deepinsight3d.main([])
    print(f">>> Fase 2 completata in {time.time() - t1:.2f}s.\n")

    print("=" * 65)
    print(f" PIPELINE DEEPINSIGHT-3D COMPLETATA IN {time.time() - t_start:.2f}s")
    print("=" * 65)


if __name__ == "__main__":
    main()
