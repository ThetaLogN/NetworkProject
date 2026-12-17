# NetworkProject — Anomaly Detection tramite Codifica Tabulare-Immagine e CNN

Questo progetto valuta diverse tecniche per trasformare flussi di traffico di rete (**CSE-CIC-IDS2018**) in immagini 2D/RGB al fine di effettuare **anomaly detection** tramite Reti Neurali Convoluzionali (CNN), analizzando il **trade-off** tra:
* **Qualità del rilevamento** (Accuracy, Macro/Weighted F1, AUC-ROC e *Detection Rate* per singola macrocategoria di attacco).
* **Overhead computazionale e di memoria** della codifica (profilato con **Scalene**) e dell'inferenza CNN (**`torchinfo`** e **`torch.profiler`**).
* **Espansione dei dati** (*data expansion*), con particolare attenzione a scenari **IoT / edge constrained**.

---

## Struttura del Repository

| Cartella / File | Descrizione |
| :--- | :--- |
| `dataset/` | Contiene l'archivio verificato `CICIDS2018.csv.gz` (200.000 flussi, 78 feature + `Label` in 6 macrocategorie), `ensure_dataset.py` (verifica SHA-256), `prepare_cicids2018.py` (estrazione dai CSV grezzi) e `split_by_attack.py`. |
| `deepinsight/` | Pipeline **DeepInsight 2D** (`40×40×1` `float32`) + `plot_images.py` per diagnostica grafica separata. |
| `deepInsight-3D/` | Pipeline **DeepInsight-3D** su layer direzionali allineati `fwd` / `bwd` / `ratio` (`40×40×3` RGB `uint8`). |
| `gaf/` | Pipeline **Gramian Angular Field** (GASF + GADF, `2×40×40` `float32`). |
| `igaf/` | Pipeline **Improved GAF** basata su FFT ampiezza/fase + dati grezzi (`78×78×3` RGB `uint8`). |
| `cnn/` | Registro modulare architetture CNN (`models.py`), training/valutazione deterministica (`train.py`) e profiling architetturale/operazionale (`test_resnet18.py`). |
| `run_experiments.py` | Orchestratore CLI unico per generare immagini, profilare, addestrare/cambiare CNN e verificare i risultati. |

---

## 1. Installazione e Preparazione Ambiente

Richiede **Python 3.10+**:

```bash
git clone https://github.com/ThetaLogN/NetworkProject.git
cd NetworkProject

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

* **SHA-256 `CICIDS2018.csv`:** `fcc1ddc4624a629cfce8f70d225efe28b028bf430ae6d6cdd01835e0d567e778`

---

## 2. Lista Completa dei Comandi Disponibili

Tutti i comandi vanno lanciati dalla root del repository (`NetworkProject/`).

### A. Verifica Riproducibilità (Revisione Rapida)
```bash
# Verifica SHA-256 dataset, esegue unit test, mostra modelli CNN e valuta tutti i checkpoint salvati:
python3 run_experiments.py verify

# Vedere tutte le opzioni CLI dell'orchestratore:
python3 run_experiments.py --help
```

---

### B. Gestione Dataset (`dataset/`)
```bash
# Decomprimere automaticamente CICIDS2018.csv.gz e verificare l'hash SHA-256:
python3 dataset/ensure_dataset.py

# Rigenerare CICIDS2018.csv da zero a partire dai 10 CSV grezzi in dataset/cicids18/ (6 macrocategorie):
python3 dataset/prepare_cicids2018.py --input-dir dataset/cicids18 --sample-size 200000 --seed 42

# Rigenerare mantenendo tutte le 15 sottoclassi originali (senza accorpamento):
python3 dataset/prepare_cicids2018.py --input-dir dataset/cicids18 --sample-size 200000 --keep-subclasses

# Dividere il dataset in file CSV separati per singola tipologia di attacco (dataset/by_attack/):
python3 dataset/split_by_attack.py
```

---

### C. Generazione Immagini (`.npy`) e Immagini PNG per Categoria (`encode` / `plot`)

Generazione dei tensori `.npy` (senza overhead grafico):
```bash
python3 run_experiments.py encode --dataset deepinsight
python3 run_experiments.py encode --dataset deepinsight3d
python3 run_experiments.py encode --dataset gaf
python3 run_experiments.py encode --dataset igaf
python3 run_experiments.py encode --dataset all
```

Generazione delle **6 immagini PNG singole** (`Benign`, `DOS`, `Bruteforce`, `Bot`, `Infiltration`, `Web attack`) + griglia comparativa `all_attacks_grid.png` per ciascun algoritmo (se i `.npy` mancano, li genera automaticamente):
```bash
python3 run_experiments.py plot --dataset deepinsight      # salva in deepinsight/image/ e deepinsight/image/attacks/
python3 run_experiments.py plot --dataset deepinsight3d    # salva in deepInsight-3D/image/ e deepInsight-3D/image/attacks/
python3 run_experiments.py plot --dataset gaf              # salva in gaf/image/ e gaf/image/attacks/
python3 run_experiments.py plot --dataset igaf             # salva in igaf/image/ e igaf/image/attacks/
python3 run_experiments.py plot --dataset all              # genera i PNG delle 6 categorie per tutti e 4 gli algoritmi
```

---

### D. Profilazione Computazionale e RAM con Scalene (`profile`)

Profilazione pura degli algoritmi di codifica (senza overhead grafico di Matplotlib):
```bash
python3 run_experiments.py profile --dataset deepinsight     # salva profile_deepinsight.json
python3 run_experiments.py profile --dataset deepinsight3d   # salva profile_di3d.json
python3 run_experiments.py profile --dataset gaf             # salva profile_gaf.json
python3 run_experiments.py profile --dataset igaf            # salva profile_igaf.json
python3 run_experiments.py profile --dataset all             # profila tutti e 4 in sequenza
```

*(Equivalente diretto Scalene, es.: `scalene run -o profile_gaf.json gaf/gaf_transform.py`)*

---

### E. Elenco e Scelta delle Architetture CNN (`models`)
```bash
# Mostra tutte le CNN registrate con numero di parametri e peso in MB:
python3 run_experiments.py models
```
Valori validi per `--model`:
* `resnet18` *(default, 11.18M parametri)*
* `resnet34` *(21.29M parametri)*
* `mobilenet_v3_small` *(1.52M parametri — leggera per IoT/Edge)*
* `mobilenet_v3_large` *(4.20M parametri)*
* `shufflenet_v2_x1_0` *(1.26M parametri — leggera per IoT/Edge)*
* `efficientnet_b0` *(4.01M parametri)*
* `tinycnn` *(93.7K parametri — baseline minimale)*

---

### F. Benchmark Completo: Training CNN + `torchinfo` + `torch.profiler` (`benchmark`)

*(Di default `--task` è impostato su **`multiclass` a 6 classi**: `Benign`, `Bot`, `Bruteforce`, `DOS`, `Infiltration`, `Web attack`; puoi passare `--task binary` in qualsiasi momento per la classificazione binaria a 2 classi.)*

```bash
# Multiclasse a 6 classi (default) sui 4 algoritmi con ResNet-18:
python3 run_experiments.py benchmark --dataset deepinsight --model resnet18 --epochs 15
python3 run_experiments.py benchmark --dataset deepinsight3d --model resnet18 --epochs 15
python3 run_experiments.py benchmark --dataset gaf --model resnet18 --epochs 15
python3 run_experiments.py benchmark --dataset igaf --model resnet18 --epochs 15

# Eseguire un modello su TUTTI e 4 gli algoritmi in automatico:
python3 run_experiments.py benchmark --dataset all --model resnet18 --epochs 15

# Cambiare architettura CNN (es. reti leggere a 6 classi per IoT / Edge) senza rigenerare le immagini:
python3 run_experiments.py benchmark --dataset deepinsight --model mobilenet_v3_small --epochs 15
python3 run_experiments.py benchmark --dataset deepinsight --model mobilenet_v3_large --epochs 15
python3 run_experiments.py benchmark --dataset deepinsight --model shufflenet_v2_x1_0 --epochs 15
python3 run_experiments.py benchmark --dataset deepinsight --model efficientnet_b0 --epochs 15
python3 run_experiments.py benchmark --dataset deepinsight --model resnet34 --epochs 15
python3 run_experiments.py benchmark --dataset deepinsight --model tinycnn --epochs 15

# Modalità binaria (2 classi: BENIGN vs ATTACK) passando --task binary:
python3 run_experiments.py benchmark --dataset deepinsight --model resnet18 --task binary --epochs 15

# Solo valutazione rapida di un checkpoint già addestrato + torchinfo/profiler (senza riaddestrare):
python3 run_experiments.py benchmark --dataset deepinsight --model resnet18 --task multiclass --eval-only
python3 run_experiments.py benchmark --dataset deepinsight --model resnet18 --task binary --eval-only
```

---

### G. Comandi Diretti su Singoli Script CNN (`cnn/train.py`, `cnn/test_resnet18.py`)

Se vuoi eseguire separatamente il solo training o il solo profiling `torchinfo`/`torch.profiler` con parametri personalizzati:

```bash
# Solo training con iperparametri custom (learning rate, batch size, pesi pretrained ImageNet, seed):
python3 cnn/train.py --dataset deepinsight --model resnet18 --epochs 15 --batch-size 128 --lr 1e-4 --random-state 42
python3 cnn/train.py --dataset gaf --model mobilenet_v3_small --epochs 15 --pretrained

# Solo valutazione sul test set di un checkpoint salvato in cnn/checkpoints/:
python3 cnn/train.py --dataset deepinsight --model resnet18 --eval-only

# Solo analisi strutturale (torchinfo) + latenza operatori (torch.profiler) per qualsiasi CNN e dataset:
python3 cnn/test_resnet18.py --model resnet18 --dataset deepinsight
python3 cnn/test_resnet18.py --model resnet18 --dataset igaf
python3 cnn/test_resnet18.py --model mobilenet_v3_small --dataset deepinsight

# Esecuzione test unitari DeepInsight:
python3 deepinsight/tests/run_tests_manually.py
```

---

## 3. File di Output Generati

* **Pesi migliori CNN:** `cnn/checkpoints/<model>_best_<dataset>.pt`
* **Metriche complete, Matrice di Confusione e Detection Rate per attacco:**
  * `cnn/results/results_<dataset>.json` *(per `resnet18`)*
  * `cnn/results/results_<model>_<dataset>.json` *(per tutte le altre CNN)*
* **Curva ROC:** `cnn/results/roc_curve_<model>_<dataset>.png`
* **Specifica `torchinfo` + tabella `torch.profiler`:** `cnn/results/overhead_<model>_<dataset>.json`
* **Timeline Chrome/Perfetto singola inferenza:** `cnn/results/trace_<model>_<dataset>.json`
* **Profili Scalene codifica:** `profile_deepinsight.json`, `profile_di3d.json`, `profile_gaf.json`, `profile_igaf.json`

---

## 4. Aggiungere una Nuova CNN Personalizzata

Apri `cnn/models.py` e aggiungi una funzione decorata con `@register_model("nome_cnn")`:

```python
@register_model("mia_cnn")
def _build_mia_cnn(num_classes: int = 2, pretrained: bool = False) -> nn.Module:
    return MiaArchitetturaCNN(num_classes=num_classes)
```
Sarà immediatamente utilizzabile in `run_experiments.py`, `cnn/train.py` e `cnn/test_resnet18.py` tramite `--model mia_cnn`.
