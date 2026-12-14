"""Entrena MobileNetV3-Small sobre los recortes de mano (O2).

Selección por balanced accuracy en VAL; test no se usa aquí.
Cada corrida guarda en data/runs/<name>/:
    config.json    argumentos de la corrida
    history.json   métricas por época
    best.pt        pesos de la mejor época (según bal_acc en val)
    val_logits.npz logits de val de la mejor época (para el notebook 03)

Uso:
    python train_cnn.py --name pilot --epochs 1                # piloto
    python train_cnn.py --name lr1e-3_ds --lr 1e-3              # ImageNet + downscale
    python train_cnn.py --name lr1e-3_nods --lr 1e-3 --no-downscale
    python train_cnn.py --name scratch --scratch --lr 3e-3      # sin ImageNet
    python train_cnn.py --name best_s1 ... --seed 1             # semillas
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

import cnn_data
from hagrid import CLASSES

ROOT = Path(__file__).parent
RUNS_DIR = ROOT / "data/runs"


def build_model(pretrained=True):
    """MobileNetV3-Small con la última capa cambiada a len(CLASSES) salidas.

    Args:
        pretrained: si True, parte de los pesos de ImageNet; si no, desde cero.
    """
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(CLASSES))
    return model


def set_seed(seed):
    """Fija las semillas de Python, NumPy y PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Evalúa en un loader.

    Returns:
        dict con loss, bal_acc y macro_f1, y los logits (n, k) en NumPy.
    """
    model.eval()
    logits, labels, total_loss = [], [], 0.0
    for x, y in loader:
        x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
        y = y.to(device, non_blocking=True)
        out = model(x)
        total_loss += criterion(out, y).item() * len(y)
        logits.append(out.cpu())
        labels.append(y.cpu())
    logits = torch.cat(logits).numpy()
    labels = torch.cat(labels).numpy()
    pred = logits.argmax(1)
    return {
        "loss": total_loss / len(labels),
        "bal_acc": balanced_accuracy_score(labels, pred),
        "macro_f1": f1_score(labels, pred, average="macro"),
    }, logits


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="nombre de la corrida (carpeta en data/runs)")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-3, help="tasa de aprendizaje máxima")
    parser.add_argument("--wd", type=float, default=1e-2, help="weight decay de AdamW")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--no-downscale", action="store_true", help="sin RandomDownscale")
    parser.add_argument("--scratch", action="store_true", help="sin preentrenamiento en ImageNet")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    out_dir = RUNS_DIR / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    set_seed(args.seed)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    # fp32 a propósito: con ROCm 10 + RX 9070 XT (gfx1201), la precisión mixta
    # (bf16 y fp16) produce un "Memory access fault" en los kernels GEMM.

    train_loader, val_loader = cnn_data.make_loaders(
        args.batch, args.workers, downscale=not args.no_downscale)

    model = build_model(pretrained=not args.scratch).to(device).to(memory_format=torch.channels_last)
    weights = cnn_data.class_weights(train_loader.dataset.labels).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    # OneCycle: calentamiento corto y luego descenso coseno, por paso
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.epochs * len(train_loader))

    n_params = sum(p.numel() for p in model.parameters())
    print(f"{args.name}: {n_params/1e6:.2f} M parámetros | "
          f"{len(train_loader)} lotes/época | {torch.cuda.get_device_name()}")

    history, best = [], -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.perf_counter()
        train_loss, n_seen = 0.0, 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            out = model(x)
            loss = criterion(out, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            train_loss += loss.item() * len(y)
            n_seen += len(y)
        train_s = time.perf_counter() - t0

        val, logits = evaluate(model, val_loader, criterion, device)
        row = {"epoch": epoch, "train_loss": train_loss / n_seen, **{f"val_{k}": v for k, v in val.items()},
               "train_s": train_s, "lr": scheduler.get_last_lr()[0]}
        history.append(row)
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))

        mark = ""
        if val["bal_acc"] > best:
            best = val["bal_acc"]
            torch.save(model.state_dict(), out_dir / "best.pt")
            np.savez(out_dir / "val_logits.npz", logits=logits,
                     labels=val_loader.dataset.labels.numpy(), epoch=epoch)
            mark = " *"
        print(f"época {epoch:2d}/{args.epochs}  train_loss {row['train_loss']:.4f}  "
              f"val_loss {val['loss']:.4f}  bal_acc {val['bal_acc']:.4f}  "
              f"macro_f1 {val['macro_f1']:.4f}  ({train_s:.0f} s){mark}", flush=True)

    print(f"mejor bal_acc en val: {best:.4f} -> {out_dir}")


if __name__ == "__main__":
    main()
