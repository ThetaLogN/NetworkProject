"""Garantisce la disponibilita' e l'integrita' (SHA-256) di dataset/CICIDS2018.csv.

Se CICIDS2018.csv non e' presente su disco ma esiste l'archivio compresso
CICIDS2018.csv.gz (incluso nel repository), lo decomprime automaticamente
e verifica il checksum SHA-256 per garantire riproducibilita' bit-per-bit.
"""

import argparse
import gzip
import hashlib
import os
import shutil

EXPECTED_SHA256 = "fcc1ddc4624a629cfce8f70d225efe28b028bf430ae6d6cdd01835e0d567e778"


def compute_sha256(path: str, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def ensure_dataset(verify_hash: bool = True) -> str:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(base_dir, "CICIDS2018.csv")
    gz_path = os.path.join(base_dir, "CICIDS2018.csv.gz")

    if not os.path.exists(csv_path):
        if not os.path.exists(gz_path):
            raise FileNotFoundError(
                f"Dataset non trovato ne' in {csv_path} ne' in {gz_path}. "
                "Eseguire dataset/prepare_cicids2018.py dai CSV grezzi oppure ripristinare CICIDS2018.csv.gz."
            )
        print(f"Decompressione di {gz_path} -> {csv_path}...")
        with gzip.open(gz_path, "rb") as f_in, open(csv_path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        print("Decompressione completata.")

    if verify_hash:
        actual = compute_sha256(csv_path)
        if actual != EXPECTED_SHA256:
            raise ValueError(
                f"Checksum SHA-256 non corrispondente per {csv_path}!\n"
                f"  Atteso:  {EXPECTED_SHA256}\n"
                f"  Trovato: {actual}"
            )
        print(f"[OK] Dataset verificato: {csv_path} (SHA-256: {actual[:16]}...)")

    return csv_path


def main():
    parser = argparse.ArgumentParser(description="Decomprime e verifica dataset/CICIDS2018.csv.")
    parser.add_argument("--no-verify", action="store_true", help="Salta la verifica SHA-256")
    args = parser.parse_args()
    ensure_dataset(verify_hash=not args.no_verify)


if __name__ == "__main__":
    main()
