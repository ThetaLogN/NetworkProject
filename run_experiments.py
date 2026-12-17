"""Orchestratore unico per eseguire, profilare e verificare tutti gli esperimenti.

Comandi principali:
  1. Elenco architetture CNN disponibili:
       python3 run_experiments.py models

  2. Generazione immagini per uno o tutti gli algoritmi:
       python3 run_experiments.py encode --dataset gaf
       python3 run_experiments.py encode --dataset all

  3. Profilazione computazionale/RAM della codifica con Scalene:
       python3 run_experiments.py profile --dataset gaf

  4. Training CNN + analisi torchinfo + torch.profiler (qualsiasi algoritmo e qualsiasi CNN):
       python3 run_experiments.py benchmark --dataset gaf --model resnet18 --epochs 15
       python3 run_experiments.py benchmark --dataset deepinsight --model mobilenet_v3_small --epochs 15

  5. Verifica riproducibilita' per revisione (controllo SHA-256 dataset, unit test, valutazione checkpoint):
       python3 run_experiments.py verify
"""

import argparse
import os
import subprocess
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from cnn.models import get_model, list_models
from dataset.ensure_dataset import ensure_dataset

ALGORITHMS = ["deepinsight", "deepinsight3d", "gaf", "igaf"]

ENCODE_INFO = {
    "deepinsight": {
        "script": os.path.join(ROOT_DIR, "deepinsight", "deepinsight.py"),
        "profile_out": os.path.join(ROOT_DIR, "profile_deepinsight.json"),
        "image_npy": os.path.join(ROOT_DIR, "deepinsight", "image", "cicids_images.npy"),
    },
    "deepinsight3d": {
        "script": os.path.join(ROOT_DIR, "deepInsight-3D", "run_deepinsight3d.py"),
        "profile_out": os.path.join(ROOT_DIR, "profile_di3d.json"),
        "image_npy": os.path.join(ROOT_DIR, "deepInsight-3D", "output", "cicids_3d", "rgb.npy"),
    },
    "gaf": {
        "script": os.path.join(ROOT_DIR, "gaf", "gaf_transform.py"),
        "profile_out": os.path.join(ROOT_DIR, "profile_gaf.json"),
        "image_npy": os.path.join(ROOT_DIR, "gaf", "output", "cicids", "gaf_images.npy"),
    },
    "igaf": {
        "script": os.path.join(ROOT_DIR, "igaf", "igaf_transform.py"),
        "profile_out": os.path.join(ROOT_DIR, "profile_igaf.json"),
        "image_npy": os.path.join(ROOT_DIR, "igaf", "output", "cicids_igaf", "igaf_images.npy"),
    },
}


def _expand_datasets(ds_arg: str):
    return ALGORITHMS if ds_arg == "all" else [ds_arg]


def _run_cmd(cmd):
    print(f"\n$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=ROOT_DIR, check=True)


def cmd_models(args):
    task = getattr(args, "task", "multiclass") if args is not None else "multiclass"
    num_classes = 6 if task == "multiclass" else 2
    print(f"\nArchitetture CNN registrate in cnn/models.py ({num_classes} classi - {task}):")
    print(f"  {'Modello':<22} {'Parametri':>14} {'Peso FP32 (MB)':>16}")
    print("  " + "-" * 54)
    for name in list_models():
        m = get_model(name, num_classes=num_classes, pretrained=False)
        n_params = sum(p.numel() for p in m.parameters())
        mb = (n_params * 4) / (1024 ** 2)
        print(f"  {name:<22} {n_params:>14,} {mb:>15.2f}")
    print()


def cmd_encode(args):
    ensure_dataset(verify_hash=True)
    for alg in _expand_datasets(args.dataset):
        info = ENCODE_INFO[alg]
        _run_cmd([sys.executable, "-u", info["script"]])


def cmd_profile(args):
    ensure_dataset(verify_hash=True)
    for alg in _expand_datasets(args.dataset):
        info = ENCODE_INFO[alg]
        _run_cmd(["scalene", "run", "-o", info["profile_out"], info["script"]])
        print(f"[OK] Profilo Scalene salvato in: {info['profile_out']}")


def cmd_plot(args):
    ensure_dataset(verify_hash=True)
    for alg in _expand_datasets(args.dataset):
        info = ENCODE_INFO[alg]
        if not os.path.exists(info["image_npy"]):
            print(f"[INFO] Immagini per '{alg}' non ancora presenti: avvio generazione automatica...")
            _run_cmd([sys.executable, "-u", info["script"]])
        _run_cmd([sys.executable, "-u", os.path.join(ROOT_DIR, "plot_categories.py"), "--dataset", alg])


def cmd_benchmark(args):
    ensure_dataset(verify_hash=True)
    for alg in _expand_datasets(args.dataset):
        info = ENCODE_INFO[alg]
        if not os.path.exists(info["image_npy"]):
            print(f"[INFO] Immagini per '{alg}' non ancora presenti: avvio generazione automatica...")
            _run_cmd([sys.executable, "-u", info["script"]])

        train_cmd = [
            sys.executable, "-u", os.path.join(ROOT_DIR, "cnn", "train.py"),
            "--dataset", alg,
            "--model", args.model,
            "--task", args.task,
            "--epochs", str(args.epochs),
            "--batch-size", str(args.batch_size),
            "--random-state", str(args.seed),
        ]
        if args.pretrained:
            train_cmd.append("--pretrained")
        if args.eval_only:
            train_cmd.append("--eval-only")
        _run_cmd(train_cmd)

        _run_cmd([
            sys.executable, "-u", os.path.join(ROOT_DIR, "cnn", "test_resnet18.py"),
            "--model", args.model,
            "--dataset", alg,
            "--task", args.task,
        ])


def cmd_verify(_args):
    print("=" * 68)
    print(" VERIFICA RIPRODUCIBILITA' E INTEGRITA' PROGETTO")
    print("=" * 68)

    # 1. Verifica SHA-256 dataset
    ensure_dataset(verify_hash=True)

    # 2. Unit test DeepInsight
    test_script = os.path.join(ROOT_DIR, "deepinsight", "tests", "run_tests_manually.py")
    if os.path.exists(test_script):
        _run_cmd([sys.executable, test_script])

    # 3. Riepilogo modelli CNN
    cmd_models(None)

    # 4. Verifica checkpoint salvati
    ckpt_dir = os.path.join(ROOT_DIR, "cnn", "checkpoints")
    found_any = False
    if os.path.isdir(ckpt_dir):
        for fname in sorted(os.listdir(ckpt_dir)):
            if not fname.endswith(".pt") or "_best_" not in fname:
                continue
            stem = fname[:-3]
            model_prefix, alg = stem.rsplit("_best_", 1)
            if model_prefix.endswith("_multiclass"):
                model_name = model_prefix[:-len("_multiclass")]
                task = "multiclass"
            else:
                model_name = model_prefix
                task = "binary"
            if alg not in ENCODE_INFO or model_name not in list_models():
                continue
            found_any = True
            info = ENCODE_INFO[alg]
            if not os.path.exists(info["image_npy"]):
                print(
                    f"\n[INFO] Checkpoint trovato ({fname}), ma il tensore immagini '{alg}' non e' ancora generato.\n"
                    f"       Generalo con: python3 run_experiments.py encode --dataset {alg}"
                )
                continue
            print(f"\n>>> Verifica checkpoint pre-addestrato: {fname} (task={task})")
            _run_cmd([
                sys.executable, "-u", os.path.join(ROOT_DIR, "cnn", "train.py"),
                "--dataset", alg,
                "--model", model_name,
                "--task", task,
                "--eval-only",
            ])
            _run_cmd([
                sys.executable, "-u", os.path.join(ROOT_DIR, "cnn", "test_resnet18.py"),
                "--model", model_name,
                "--dataset", alg,
                "--task", task,
            ])

    if not found_any:
        print("\nNessun checkpoint pre-addestrato trovato in cnn/checkpoints/.")
        print("Esegui ad esempio: python3 run_experiments.py benchmark --dataset deepinsight --model resnet18")

    print("\n" + "=" * 68)
    print(" VERIFICA COMPLETATA CON SUCCESSO")
    print("=" * 68)


def main():
    parser = argparse.ArgumentParser(description="Orchestratore esperimenti Multi-Algoritmo & Multi-CNN")
    sub = parser.add_subparsers(dest="command", required=True)

    p_mod = sub.add_parser("models", help="Mostra tutte le architetture CNN disponibili e il numero di parametri")
    p_mod.add_argument("--task", default="multiclass", choices=["multiclass", "binary"])

    p_enc = sub.add_parser("encode", help="Converte dataset/CICIDS2018.csv in immagini per uno o tutti gli algoritmi")
    p_enc.add_argument("--dataset", default="deepinsight", choices=ALGORITHMS + ["all"])

    p_prof = sub.add_parser("profile", help="Profila la fase di codifica con Scalene (senza overhead grafico)")
    p_prof.add_argument("--dataset", default="deepinsight", choices=ALGORITHMS + ["all"])

    p_plot = sub.add_parser("plot", help="Genera i PNG singoli per ciascuna delle 6 categorie (Benign, DOS, ecc.)")
    p_plot.add_argument("--dataset", default="deepinsight", choices=ALGORITHMS + ["all"])

    p_bench = sub.add_parser("benchmark", help="Esegue training/eval CNN + torchinfo + torch.profiler")
    p_bench.add_argument("--dataset", default="deepinsight", choices=ALGORITHMS + ["all"])
    p_bench.add_argument("--model", default="resnet18", choices=list_models())
    p_bench.add_argument("--task", default="multiclass", choices=["multiclass", "binary"],
                         help="multiclass (6 classi, default) oppure binary (2 classi)")
    p_bench.add_argument("--epochs", type=int, default=15)
    p_bench.add_argument("--batch-size", type=int, default=128)
    p_bench.add_argument("--seed", type=int, default=42)
    p_bench.add_argument("--pretrained", action="store_true")
    p_bench.add_argument("--eval-only", action="store_true", help="Valuta il checkpoint salvato senza riaddestrare")

    sub.add_parser("verify", help="Esegue la suite di verifica rapida (SHA-256 dataset, test, valutazione checkpoint)")

    args = parser.parse_args()
    dispatch = {
        "models": cmd_models,
        "encode": cmd_encode,
        "profile": cmd_profile,
        "plot": cmd_plot,
        "benchmark": cmd_benchmark,
        "verify": cmd_verify,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
