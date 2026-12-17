"""Script modulare e riproducibile di training/valutazione CNN per Network Anomaly Detection.

Supporta:
  - Modalita' multiclasse a 6 classi (--task multiclass: Benign, DOS, Bruteforce, Bot, Infiltration, Web attack)
    oppure binaria (--task binary: BENIGN vs ATTACK)
  - 4 tecniche di codifica (--dataset): deepinsight, deepinsight3d, gaf, igaf
  - Qualsiasi architettura registrata in cnn/models.py (--model): resnet18, mobilenet_v3_small, ...
  - Valutazione istantanea di checkpoint pre-addestrati (--eval-only) per verifica risultati

Esempi:
    python3 cnn/train.py --dataset deepinsight --model resnet18 --task multiclass --epochs 15
    python3 cnn/train.py --dataset deepinsight --model mobilenet_v3_small --task multiclass --epochs 15
    python3 cnn/train.py --dataset deepinsight --model resnet18 --task binary --eval-only
"""

import argparse
import json
import os
import random
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from cnn.models import get_model, list_models


def set_seed(seed: int):
    """Fissa tutti i generatori pseudocasuali per riproducibilita' deterministica."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class LazyMemmapDataset(torch.utils.data.Dataset):
    """Dataset PyTorch che legge le immagini al volo tramite memory mapping (mmap)."""

    def __init__(self, imgs, labels, indices, transform_fn=None):
        self.imgs = imgs
        self.labels = labels
        self.indices = indices
        self.transform_fn = transform_fn

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        arr = self.imgs[idx]
        if self.transform_fn is not None:
            arr = self.transform_fn(arr)
        if not isinstance(arr, np.ndarray):
            arr = np.array(arr)
        if arr.dtype != np.float32:
            arr = arr.astype(np.float32)
        return torch.from_numpy(arr), torch.tensor(self.labels[idx], dtype=torch.long)


def _load_raw_labels_fallback(root_dir: str, expected_len: int, candidate_paths):
    for p in candidate_paths:
        if os.path.exists(p):
            arr = np.load(p, allow_pickle=True)
            if len(arr) == expected_len:
                return np.asarray(arr, dtype=str)
    csv_path = os.path.join(root_dir, "dataset", "CICIDS2018.csv")
    if os.path.exists(csv_path):
        s = pd.read_csv(csv_path, usecols=["Label"])["Label"].astype(str).str.strip().values
        if len(s) == expected_len:
            return np.asarray(s, dtype=str)
    return None


def encode_multiclass_labels(raw_labels: np.ndarray):
    """Codifica le macrocategorie mantenendo Benign come classe 0 e ordinando le altre classi."""
    cleaned = np.char.strip(np.asarray(raw_labels, dtype=str))
    unique_vals = sorted(set(cleaned.tolist()))
    benign_names = [c for c in unique_vals if c.upper() == "BENIGN"]
    other_names = [c for c in unique_vals if c.upper() != "BENIGN"]
    class_names = benign_names + other_names
    name_to_idx = {name: idx for idx, name in enumerate(class_names)}
    y_mc = np.array([name_to_idx[val] for val in cleaned], dtype=np.int64)
    return y_mc, class_names


def load_dataset(dataset_name: str, root_dir: str, task: str = "multiclass"):
    """Carica i riferimenti memmap alle immagini e le etichette (binarie o 6-classi)."""
    dataset_name = dataset_name.lower().replace("-", "")

    if dataset_name == "deepinsight":
        img_path = os.path.join(root_dir, "deepinsight", "image", "cicids_images.npy")
        lbl_path = os.path.join(root_dir, "deepinsight", "image", "cicids_labels.npy")
        raw_candidates = [os.path.join(root_dir, "deepinsight", "data", "raw_labels.npy")]
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Immagini non trovate in: {img_path}")
        imgs = np.load(img_path, mmap_mode="r")
        labels = np.load(lbl_path)
        transform_fn = lambda img: np.stack([img, img, img], axis=0).astype(np.float32)
        sample_shape = (3, imgs.shape[1], imgs.shape[2])

    elif dataset_name in ["deepinsight3d", "di3d"]:
        dataset_name = "deepinsight3d"
        base = os.path.join(root_dir, "deepInsight-3D", "output", "cicids_3d")
        img_path = os.path.join(base, "rgb.npy")
        lbl_path = os.path.join(base, "labels.npy")
        raw_candidates = [
            os.path.join(base, "raw_labels.npy"),
            os.path.join(root_dir, "deepinsight", "data", "raw_labels.npy"),
        ]
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Immagini non trovate in: {img_path}")
        imgs = np.load(img_path, mmap_mode="r")
        labels = np.load(lbl_path)
        transform_fn = lambda img: np.transpose(img, (2, 0, 1)).astype(np.float32) / 255.0
        sample_shape = (3, imgs.shape[1], imgs.shape[2])

    elif dataset_name == "gaf":
        base = os.path.join(root_dir, "gaf", "output", "cicids")
        img_path = os.path.join(base, "gaf_images.npy")
        lbl_path = os.path.join(base, "gaf_labels.npy")
        raw_candidates = [
            os.path.join(base, "raw_labels.npy"),
            os.path.join(root_dir, "deepinsight", "data", "raw_labels.npy"),
        ]
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Immagini non trovate in: {img_path}")
        imgs = np.load(img_path, mmap_mode="r")
        labels = np.load(lbl_path)
        transform_fn = lambda img: np.concatenate([img, (img[0:1] + img[1:2]) / 2.0], axis=0).astype(np.float32)
        sample_shape = (3, imgs.shape[2], imgs.shape[3])

    elif dataset_name == "igaf":
        base = os.path.join(root_dir, "igaf", "output", "cicids_igaf")
        img_path = os.path.join(base, "igaf_images.npy")
        lbl_path = os.path.join(base, "igaf_labels.npy")
        raw_candidates = [
            os.path.join(base, "raw_labels.npy"),
            os.path.join(root_dir, "deepinsight", "data", "raw_labels.npy"),
        ]
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Immagini non trovate in: {img_path}")
        imgs = np.load(img_path, mmap_mode="r")
        labels = np.load(lbl_path)
        transform_fn = lambda img: np.transpose(img, (2, 0, 1)).astype(np.float32) / 255.0
        sample_shape = (3, imgs.shape[1], imgs.shape[2])

    else:
        raise ValueError(f"Tecnica non riconosciuta: {dataset_name}. Scegli tra: deepinsight, deepinsight3d, gaf, igaf")

    raw_labels = _load_raw_labels_fallback(root_dir, len(labels), raw_candidates)

    if task == "multiclass":
        if raw_labels is None:
            raise ValueError(
                "Impossibile trovare le etichette multiclasse (raw_labels.npy o dataset/CICIDS2018.csv) "
                f"per il dataset '{dataset_name}'."
            )
        y, class_names = encode_multiclass_labels(raw_labels)
    else:
        y = labels.astype(np.int64)
        class_names = ["BENIGN", "ATTACK"]

    print(f"Caricato dataset '{dataset_name}' ({task}): {len(y):,} campioni, shape tensore: {sample_shape}")
    unique, counts = np.unique(y, return_counts=True)
    for u, c in zip(unique, counts):
        print(f"  Classe {u} ({class_names[u]}): {c:,} campioni ({c / len(y) * 100:.2f}%)")

    return imgs, y, raw_labels, class_names, transform_fn, sample_shape


def train_one_epoch(model, loader, criterion, optimizer, device, epoch=1, total_epochs=1):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    n_batches = len(loader)
    log_step = max(1, n_batches // 5)

    for b_idx, (inputs, targets) in enumerate(loader, start=1):
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(targets).sum().item()
        total += targets.size(0)

        if sys.stdout.isatty() and (b_idx % log_step == 0 or b_idx == n_batches):
            print(
                f"\r  [Epoca {epoch:02d}/{total_epochs:02d}] Batch {b_idx}/{n_batches} "
                f"({100.0 * b_idx / n_batches:.0f}%) - loss: {running_loss / total:.4f}",
                end="",
                flush=True,
            )
    if sys.stdout.isatty():
        print("\r" + " " * 78 + "\r", end="", flush=True)

    return running_loss / total, 100.0 * correct / total


def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_targets = []
    all_probs = []

    start_time = time.time()
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            running_loss += loss.item() * inputs.size(0)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(targets.cpu().numpy())
            all_probs.append(probs)

    inference_time = (time.time() - start_time) / len(all_targets) * 1000.0
    val_loss = running_loss / len(all_targets)
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_probs = np.concatenate(all_probs, axis=0)  # (N, num_classes)

    val_acc = accuracy_score(all_targets, all_preds) * 100.0
    val_f1 = f1_score(all_targets, all_preds, average="macro")

    return val_loss, val_acc, val_f1, all_preds, all_targets, all_probs, inference_time


def resolve_paths(root_dir: str, model_name: str, dataset_name: str, task: str):
    save_dir = os.path.join(root_dir, "cnn", "checkpoints")
    results_dir = os.path.join(root_dir, "cnn", "results")
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    if task == "binary":
        ckpt = os.path.join(save_dir, f"{model_name}_best_{dataset_name}.pt")
        if model_name == "resnet18":
            res_json = os.path.join(results_dir, f"results_{dataset_name}.json")
            roc_png = os.path.join(results_dir, f"roc_curve_{dataset_name}.png")
        else:
            res_json = os.path.join(results_dir, f"results_{model_name}_{dataset_name}.json")
            roc_png = os.path.join(results_dir, f"roc_curve_{model_name}_{dataset_name}.png")
    else:
        ckpt = os.path.join(save_dir, f"{model_name}_multiclass_best_{dataset_name}.pt")
        res_json = os.path.join(results_dir, f"results_{model_name}_multiclass_{dataset_name}.json")
        roc_png = os.path.join(results_dir, f"roc_curve_{model_name}_multiclass_{dataset_name}.png")

    return ckpt, res_json, roc_png


def save_roc_plot(final_targets, final_probs, class_names, roc_auc, model_name, dataset_name, roc_path):
    num_classes = len(class_names)
    plt.figure(figsize=(7, 5.5))
    if num_classes == 2:
        fpr, tpr, _ = roc_curve(final_targets, final_probs[:, 1])
        plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.4f})")
    else:
        y_bin = label_binarize(final_targets, classes=list(range(num_classes)))
        for idx, cname in enumerate(class_names):
            fpr, tpr, _ = roc_curve(y_bin[:, idx], final_probs[:, idx])
            cls_auc = roc_auc_score(y_bin[:, idx], final_probs[:, idx])
            plt.plot(fpr, tpr, lw=1.6, label=f"{cname} (AUC = {cls_auc:.4f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=1, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve ({num_classes} classes) - {model_name} ({dataset_name})")
    plt.legend(loc="lower right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(roc_path, dpi=150)
    plt.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Addestramento e valutazione modulare CNN per Network IDS")
    parser.add_argument("--dataset", type=str, default="deepinsight",
                        choices=["deepinsight", "deepinsight3d", "gaf", "igaf"],
                        help="Tecnica di codifica da testare")
    parser.add_argument("--model", type=str, default="resnet18", choices=list_models(),
                        help=f"Architettura CNN da utilizzare (scelte: {', '.join(list_models())})")
    parser.add_argument("--task", type=str, default="multiclass", choices=["multiclass", "binary"],
                        help="Modalita' di classificazione: multiclass (6 classi, default) o binary (2 classi)")
    parser.add_argument("--epochs", type=int, default=15, help="Numero di epoche (default: 15)")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size per training")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--pretrained", action="store_true", help="Usa pesi preaddestrati ImageNet")
    parser.add_argument("--test-size", type=float, default=0.2, help="Frazione di test/validation")
    parser.add_argument("--random-state", type=int, default=42, help="Seed deterministico")
    parser.add_argument("--eval-only", action="store_true",
                        help="Valuta un checkpoint gia' salvato senza riaddestrare")
    args = parser.parse_args(argv)

    set_seed(args.random_state)

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    imgs, y, raw_labels, class_names, transform_fn, sample_shape = load_dataset(args.dataset, ROOT_DIR, task=args.task)
    num_classes = len(class_names)

    mode_str = "SOLO VALUTAZIONE (--eval-only)" if args.eval_only else f"TRAINING ({args.epochs} epoche)"
    print("\n=======================================================")
    print(f" Modello:     {args.model} (Pretrained={args.pretrained})")
    print(f" Dataset:     {args.dataset} (CICIDS2018)")
    print(f" Task:        {args.task.upper()} ({num_classes} classi: {', '.join(class_names)})")
    print(f" Modalita':   {mode_str} | Batch Size: {args.batch_size}")
    print(f" Dispositivo: {device} | Seed: {args.random_state}")
    print("=======================================================\n", flush=True)

    stratify_labels = raw_labels if (raw_labels is not None and len(raw_labels) == len(y)) else y
    indices = np.arange(len(y))
    train_idx, val_idx, y_train, _ = train_test_split(
        indices, y, test_size=args.test_size, random_state=args.random_state, stratify=stratify_labels
    )

    dl_gen = torch.Generator()
    dl_gen.manual_seed(args.random_state)
    train_loader = DataLoader(
        LazyMemmapDataset(imgs, y, train_idx, transform_fn=transform_fn),
        batch_size=args.batch_size, shuffle=True, generator=dl_gen
    )
    val_loader = DataLoader(
        LazyMemmapDataset(imgs, y, val_idx, transform_fn=transform_fn),
        batch_size=args.batch_size * 2, shuffle=False
    )

    model = get_model(args.model, num_classes=num_classes, pretrained=args.pretrained).to(device)

    class_counts = np.bincount(y_train, minlength=num_classes)
    weights = torch.tensor(
        [len(y_train) / (float(num_classes) * max(int(c), 1)) for c in class_counts],
        dtype=torch.float32
    ).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    best_checkpoint_path, result_file, roc_path = resolve_paths(ROOT_DIR, args.model, args.dataset, args.task)

    history = []
    best_epoch = 0
    time_to_best_epoch = 0.0
    total_training_time = 0.0

    if args.eval_only:
        if not os.path.exists(best_checkpoint_path):
            raise FileNotFoundError(
                f"Checkpoint non trovato in {best_checkpoint_path}. Eseguire prima il training senza --eval-only."
            )
        if os.path.exists(result_file):
            try:
                prev = json.load(open(result_file))
                history = prev.get("training_history", [])
                conv = prev.get("convergence_and_loss_stability", {})
                best_epoch = conv.get("best_epoch", 0)
                time_to_best_epoch = conv.get("time_to_best_epoch_s", 0.0)
                total_training_time = conv.get("total_training_time_s", 0.0)
            except Exception:
                pass
        print(f"Caricamento checkpoint esistente: {best_checkpoint_path}", flush=True)
    else:
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        best_val_f1 = 0.0
        best_epoch = 1

        print("\nInizio addestramento...", flush=True)
        total_start = time.time()

        for epoch in range(1, args.epochs + 1):
            ep_start = time.time()
            train_loss, train_acc = train_one_epoch(
                model, train_loader, criterion, optimizer, device, epoch=epoch, total_epochs=args.epochs
            )
            scheduler.step()

            val_loss, val_acc, val_f1, _, _, _, _ = evaluate(model, val_loader, criterion, device)
            ep_duration = time.time() - ep_start

            saved_mark = ""
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_epoch = epoch
                time_to_best_epoch = time.time() - total_start
                torch.save(model.state_dict(), best_checkpoint_path)
                saved_mark = " [*Best]"

            history.append({
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_acc, 2),
                "val_loss": round(val_loss, 4),
                "val_acc": round(val_acc, 2),
                "val_f1": round(val_f1, 4),
                "duration_s": round(ep_duration, 2),
            })

            print(
                f"Epoca [{epoch:02d}/{args.epochs:02d}] ({ep_duration:.1f}s) | "
                f"Train Loss: {train_loss:.4f} - Acc: {train_acc:.2f}% | "
                f"Val Loss: {val_loss:.4f} - Acc: {val_acc:.2f}% - Macro F1: {val_f1:.4f}{saved_mark}",
                flush=True,
            )

        total_training_time = time.time() - total_start
        print(f"\nAddestramento completato in {total_training_time:.1f}s.", flush=True)
        print(f"Caricamento dei pesi migliori da: {best_checkpoint_path}", flush=True)

    model.load_state_dict(torch.load(best_checkpoint_path, map_location=device))

    final_val_loss_eval, final_acc, final_f1, final_preds, final_targets, final_probs, inf_time = evaluate(
        model, val_loader, criterion, device
    )

    f1_weighted = float(f1_score(final_targets, final_preds, average="weighted", zero_division=0))
    prec_macro = float(precision_score(final_targets, final_preds, average="macro", zero_division=0))
    prec_weighted = float(precision_score(final_targets, final_preds, average="weighted", zero_division=0))
    rec_macro = float(recall_score(final_targets, final_preds, average="macro", zero_division=0))
    rec_weighted = float(recall_score(final_targets, final_preds, average="weighted", zero_division=0))

    if num_classes == 2:
        roc_auc = float(roc_auc_score(final_targets, final_probs[:, 1]))
    else:
        roc_auc = float(roc_auc_score(final_targets, final_probs, multi_class="ovr", average="macro"))

    prec_per_class = precision_score(final_targets, final_preds, average=None, zero_division=0)
    rec_per_class = recall_score(final_targets, final_preds, average=None, zero_division=0)
    f1_per_class = f1_score(final_targets, final_preds, average=None, zero_division=0)
    class_support = np.bincount(final_targets, minlength=num_classes)

    per_class_dict = {}
    for idx, cname in enumerate(class_names):
        per_class_dict[cname] = {
            "precision": round(float(prec_per_class[idx]), 4),
            "recall": round(float(rec_per_class[idx]), 4),
            "f1_score": round(float(f1_per_class[idx]), 4),
            "support": int(class_support[idx]),
        }

    attack_detection_rates = {}
    if raw_labels is not None and len(raw_labels) == len(y):
        val_raw = np.asarray(raw_labels[val_idx], dtype=str)
        unique_raw, raw_counts = np.unique(val_raw, return_counts=True)
        name_to_idx = {name: i for i, name in enumerate(class_names)}
        for idx_cls in np.argsort(-raw_counts):
            cls_name = str(unique_raw[idx_cls])
            if cls_name.strip().upper() == "BENIGN":
                continue
            mask = val_raw == cls_name
            tot_cls = int(np.sum(mask))
            if num_classes == 2:
                det_cls = int(np.sum(final_preds[mask] == 1))
                entry = {
                    "detected": det_cls,
                    "total": tot_cls,
                    "detection_rate_pct": round(100.0 * det_cls / tot_cls, 2) if tot_cls > 0 else 0.0,
                }
            else:
                target_idx = name_to_idx[cls_name]
                exact_cls = int(np.sum(final_preds[mask] == target_idx))
                any_attack_cls = int(np.sum(final_preds[mask] != 0))
                entry = {
                    "identified_exact": exact_cls,
                    "detected_as_attack": any_attack_cls,
                    "total": tot_cls,
                    "exact_identification_rate_pct": round(100.0 * exact_cls / tot_cls, 2) if tot_cls > 0 else 0.0,
                    "anomaly_detection_rate_pct": round(100.0 * any_attack_cls / tot_cls, 2) if tot_cls > 0 else 0.0,
                }
            attack_detection_rates[cls_name] = entry

    save_roc_plot(final_targets, final_probs, class_names, roc_auc, args.model, args.dataset, roc_path)

    if history:
        val_loss_series = [h["val_loss"] for h in history]
        last_k = min(5, len(val_loss_series))
        loss_stability_std = float(np.std(val_loss_series[-last_k:]))
        final_train_loss = history[-1]["train_loss"]
        final_val_loss = history[-1]["val_loss"]
        loss_gap = float(abs(final_val_loss - final_train_loss))
    else:
        loss_stability_std = 0.0
        final_train_loss = 0.0
        final_val_loss = float(final_val_loss_eval)
        loss_gap = 0.0

    print("\n" + "=" * 64)
    print(f" REPORT FINALE - {args.model.upper()} su {args.dataset.upper()} ({args.task.upper()}, {num_classes} classi)")
    print("=" * 64)
    print(f"Accuratezza Test:       {final_acc:.2f}%")
    print(f"Macro F1-Score:         {final_f1:.4f}")
    print(f"Weighted F1-Score:      {f1_weighted:.4f}")
    print(f"Macro Precision:        {prec_macro:.4f}")
    print(f"Macro Recall:           {rec_macro:.4f}")
    print(f"AUC-ROC (Macro OvR):    {roc_auc:.4f}")
    print(f"Latenza di inferenza:   {inf_time:.3f} ms / campione")
    if best_epoch:
        print(f"Epoca di convergenza:   Epoca {best_epoch} ({time_to_best_epoch:.1f}s)")
        print(f"Stabilita' Loss (std u. 5 ep): {loss_stability_std:.5f}")

    cm = confusion_matrix(final_targets, final_preds)
    print(f"\nMatrice di Confusione ({num_classes}x{num_classes}, ordine: {class_names}):")
    print(cm)

    if attack_detection_rates:
        print("\nRilevazione per Tipologia di Attacco:")
        for cls_name, info in attack_detection_rates.items():
            if num_classes == 2:
                print(f"  {cls_name}: {info['detected']} / {info['total']} ({info['detection_rate_pct']:.2f}%)")
            else:
                print(
                    f"  {cls_name}: identificati esatti {info['identified_exact']}/{info['total']} "
                    f"({info['exact_identification_rate_pct']:.2f}%) | "
                    f"rilevati come attacco {info['detected_as_attack']}/{info['total']} "
                    f"({info['anomaly_detection_rate_pct']:.2f}%)"
                )

    print("\nClassification Report:")
    print(classification_report(final_targets, final_preds, target_names=class_names, digits=4, zero_division=0))

    if not args.eval_only or not os.path.exists(result_file):
        result_data = {
            "model": args.model,
            "dataset": args.dataset,
            "task": args.task,
            "num_classes": num_classes,
            "class_names": class_names,
            "input_shape": list(sample_shape),
            "epochs": args.epochs if not args.eval_only else len(history),
            "batch_size": args.batch_size,
            "pretrained": args.pretrained,
            "random_state": args.random_state,
            "training_quality": {
                "test_accuracy": round(final_acc, 4),
                "macro_f1": round(final_f1, 4),
                "weighted_f1": round(f1_weighted, 4),
                "macro_precision": round(prec_macro, 4),
                "weighted_precision": round(prec_weighted, 4),
                "macro_recall": round(rec_macro, 4),
                "weighted_recall": round(rec_weighted, 4),
                "roc_auc": round(roc_auc, 6),
                "per_class": per_class_dict,
                "attack_detection_rates": attack_detection_rates,
            },
            "convergence_and_loss_stability": {
                "total_training_time_s": round(total_training_time, 2),
                "best_epoch": int(best_epoch),
                "time_to_best_epoch_s": round(time_to_best_epoch, 2),
                "epochs_to_converge": int(best_epoch),
                "final_train_loss": round(final_train_loss, 4),
                "final_val_loss": round(final_val_loss, 4),
                "train_val_loss_gap": round(loss_gap, 4),
                "loss_stability_std_last_5_epochs": round(loss_stability_std, 6),
                "is_stable": bool(loss_stability_std < 0.01),
            },
            "inference_latency_ms": round(inf_time, 4),
            "confusion_matrix": cm.tolist(),
            "training_history": history,
        }
        with open(result_file, "w") as f:
            json.dump(result_data, f, indent=4)
        print(f"Metriche salvate in: {result_file}\n")


if __name__ == "__main__":
    main()
