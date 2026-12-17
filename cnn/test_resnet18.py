"""Analisi architetturale (torchinfo) e profilazione singola inferenza (torch.profiler)
per qualsiasi combinazione Modello CNN x Algoritmo di codifica x Task (6 classi o binario).

Esempi:
    python3 cnn/test_resnet18.py --model resnet18 --dataset deepinsight --task multiclass
    python3 cnn/test_resnet18.py --model mobilenet_v3_small --dataset igaf --task multiclass
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile
from torchinfo import summary

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from cnn.models import get_model, list_models


def infer_spatial_size(dataset_name: str, root_dir: str):
    """Determina la dimensione spaziale (H, W) del dataset (legge la shape memmap se presente)."""
    d = dataset_name.lower().replace("-", "")
    candidates = {
        "deepinsight": (os.path.join(root_dir, "deepinsight", "image", "cicids_images.npy"), (1, 2), (40, 40)),
        "deepinsight3d": (os.path.join(root_dir, "deepInsight-3D", "output", "cicids_3d", "rgb.npy"), (1, 2), (40, 40)),
        "gaf": (os.path.join(root_dir, "gaf", "output", "cicids", "gaf_images.npy"), (2, 3), (40, 40)),
        "igaf": (os.path.join(root_dir, "igaf", "output", "cicids_igaf", "igaf_images.npy"), (1, 2), (78, 78)),
    }
    if d not in candidates:
        return (40, 40)
    path, axes, fallback = candidates[d]
    if os.path.exists(path):
        arr = np.load(path, mmap_mode="r")
        return (int(arr.shape[axes[0]]), int(arr.shape[axes[1]]))
    return fallback


def main(argv=None):
    parser = argparse.ArgumentParser(description="Profilazione torchinfo e torch.profiler per modelli CNN IDS")
    parser.add_argument("--model", default="resnet18", choices=list_models(),
                        help=f"Architettura CNN (scelte: {', '.join(list_models())})")
    parser.add_argument("--dataset", default="deepinsight",
                        choices=["deepinsight", "deepinsight3d", "gaf", "igaf"],
                        help="Tecnica di codifica (determina la risoluzione di input)")
    parser.add_argument("--task", default="multiclass", choices=["multiclass", "binary"],
                        help="multiclass (6 classi, default) oppure binary (2 classi)")
    args = parser.parse_args(argv)

    torch.manual_seed(42)
    num_classes = 6 if args.task == "multiclass" else 2
    h, w = infer_spatial_size(args.dataset, ROOT_DIR)
    input_size = (1, 3, h, w)

    model = get_model(args.model, num_classes=num_classes, pretrained=False)
    model.eval()

    print(
        f"=== 1. RIEPILOGO ARCHITETTURA ({args.model} su {args.dataset}, "
        f"task={args.task} [{num_classes} classi], input={input_size}) ==="
    )
    stats = summary(
        model,
        input_size=input_size,
        col_names=["input_size", "output_size", "num_params", "mult_adds"],
    )

    print(f"\n=== 2. OVERHEAD DECISIONE SINGOLA FOTO (torch.profiler, {h}x{w}, {num_classes} classi) ===")
    img = torch.randn(*input_size)

    with torch.no_grad():
        for _ in range(5):
            _ = model(img)

    with torch.no_grad():
        with profile(
            activities=[ProfilerActivity.CPU],
            record_shapes=True,
            profile_memory=True,
        ) as prof:
            _ = model(img)

    averages = prof.key_averages()
    print(averages.table(sort_by="cpu_time_total", row_limit=10))

    results_dir = os.path.join(ROOT_DIR, "cnn", "results")
    os.makedirs(results_dir, exist_ok=True)
    suffix = f"{args.model}_multiclass_{args.dataset}" if args.task == "multiclass" else f"{args.model}_{args.dataset}"
    trace_path = os.path.join(results_dir, f"trace_{suffix}.json")
    prof.export_chrome_trace(trace_path)

    total_self_cpu_us = sum(item.self_cpu_time_total for item in averages)
    top_ops = []
    for item in sorted(averages, key=lambda x: x.cpu_time_total, reverse=True)[:10]:
        top_ops.append({
            "name": item.key,
            "calls": int(item.count),
            "cpu_total_pct": round(100.0 * item.cpu_time_total / max(total_self_cpu_us, 1e-9), 2),
            "cpu_total_us": round(float(item.cpu_time_total), 2),
            "cpu_avg_us": round(float(item.cpu_time), 2),
            "cpu_memory_bytes": int(item.cpu_memory_usage),
        })

    overhead_summary = {
        "model": args.model,
        "dataset": args.dataset,
        "task": args.task,
        "num_classes": num_classes,
        "input_shape": list(input_size),
        "torchinfo": {
            "total_params": int(stats.total_params),
            "trainable_params": int(stats.trainable_params),
            "total_mult_adds_m": round(stats.total_mult_adds / 1e6, 4),
            "input_size_mb": round(stats.total_input / (1024 ** 2), 4),
            "forward_backward_size_mb": round(stats.total_output_bytes / (1024 ** 2), 4),
            "params_size_mb": round(stats.total_param_bytes / (1024 ** 2), 4),
            "estimated_total_mb": round(
                (stats.total_input + stats.total_output_bytes + stats.total_param_bytes) / (1024 ** 2), 4
            ),
        },
        "torch_profiler": {
            "self_cpu_total_ms": round(total_self_cpu_us / 1000.0, 4),
            "top_operators": top_ops,
        },
    }
    out_json = os.path.join(results_dir, f"overhead_{suffix}.json")
    with open(out_json, "w") as f:
        json.dump(overhead_summary, f, indent=4)

    print(f"Riepilogo overhead salvato in: {out_json}")
    print(f"Traccia salvata in: {trace_path}")


if __name__ == "__main__":
    main()
