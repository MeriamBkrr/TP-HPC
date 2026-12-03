import argparse
import copy
import os
import time

import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from common import (
    CUBDataset,
    EmbeddingNet,
    PKSampler,
    append_csv,
    cub_test_transform,
    cub_train_transform,
    get_device,
    make_loader,
    recall_at_k,
    seed_everything,
)
from losses import ArcFaceHead, batch_hard_triplet


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--loss", choices=["none", "triplet", "arcface"], required=True)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-p", type=int, default=16)
    p.add_argument("--batch-k", type=int, default=4)
    p.add_argument("--margin", type=float, default=0.2)
    p.add_argument("--arc-s", type=float, default=30.0)
    p.add_argument("--arc-m", type=float, default=0.3)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


@torch.no_grad()
def extract_embeddings(model, loader, device, raw=False):
    model.eval()
    embeddings, labels = [], []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        x = x.to(memory_format=torch.channels_last)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            z = model(x, raw=raw)

        embeddings.append(z.float().cpu())
        labels.append(y)

    return torch.cat(embeddings), torch.cat(labels)


def evaluate(model, loader, device, raw=False):
    embeddings, labels = extract_embeddings(model, loader, device, raw=raw)
    return recall_at_k(embeddings, labels, ks=(1, 2, 4, 8), device=device)


def main():
    args = parse_args()
    seed_everything(args.seed)

    device = get_device()
    print(f"Device : {device}")
    print(f"Expérience : {args.tag} | loss={args.loss}")

    # Classes 1–80 pour l'entraînement, 81–100 pour la validation,
    # 101–200 pour le test.
    train_ds = CUBDataset("train", cub_train_transform(), labels=range(80))
    train_eval_ds = CUBDataset("train", cub_test_transform(), labels=range(80))
    val_ds = CUBDataset("train", cub_test_transform(), labels=range(80, 100))
    test_ds = CUBDataset("test", cub_test_transform(), labels=range(100, 200))

    print(
        f"Images : train={len(train_ds)}, "
        f"validation={len(val_ds)}, test={len(test_ds)}"
    )

    train_sampler = PKSampler(
        train_ds.labels,
        P=args.batch_p,
        K=args.batch_k,
        seed=args.seed,
    )

    train_loader = make_loader(
        train_ds,
        batch_sampler=train_sampler,
        workers=args.workers,
        seed=args.seed,
    )
    train_eval_loader = make_loader(
        train_eval_ds, batch_size=128, workers=args.workers, seed=args.seed
    )
    val_loader = make_loader(
        val_ds, batch_size=128, workers=args.workers, seed=args.seed
    )
    test_loader = make_loader(
        test_ds, batch_size=128, workers=args.workers, seed=args.seed
    )

    model = EmbeddingNet(dim=128, pretrained=True).to(device)
    model = model.to(memory_format=torch.channels_last)

    # La référence ImageNet utilise directement les représentations h de 512 dimensions.
    raw = args.loss == "none"

    if args.loss == "arcface":
        head = ArcFaceHead(
            dim=128,
            n_classes=80,
            s=args.arc_s,
            m=args.arc_m,
        ).to(device)
    else:
        head = None

    optimizer = None
    scheduler = None

    if args.loss != "none":
        parameters = list(model.parameters())
        if head is not None:
            parameters += list(head.parameters())

        optimizer = torch.optim.AdamW(
            parameters,
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs
        )

    writer = SummaryWriter(log_dir=f"runs/cub_{args.tag}")
    best_recall = -1.0
    best_epoch = 0
    best_model_state = None
    best_head_state = None
    start = time.time()

    if args.loss == "none":
        print("\nÉvaluation de la référence ImageNet (sans entraînement).")
        val_metrics = evaluate(model, val_loader, device, raw=True)
        best_recall = val_metrics[1]
        best_epoch = 0
        best_model_state = copy.deepcopy(model.state_dict())

        print("Validation :", val_metrics)

    else:
        for epoch in range(1, args.epochs + 1):
            model.train()
            if head is not None:
                head.train()

            total_loss = 0.0
            total_active = 0.0
            n_batches = 0

            for x, y in train_loader:
                x = x.to(device, non_blocking=True)
                x = x.to(memory_format=torch.channels_last)
                y = y.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)

                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=device.type == "cuda",
                ):
                    emb = model(x)

                # Calcul des pertes en float32 pour plus de stabilité numérique.
                emb = emb.float()

                if args.loss == "triplet":
                    loss, active = batch_hard_triplet(
                        emb, y, margin=args.margin
                    )
                    total_active += active.item()
                else:
                    loss = head(emb, y)

                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                n_batches += 1

            scheduler.step()

            mean_loss = total_loss / max(n_batches, 1)
            mean_active = (
                total_active / max(n_batches, 1)
                if args.loss == "triplet"
                else float("nan")
            )

            val_metrics = evaluate(model, val_loader, device)

            writer.add_scalar("train/loss", mean_loss, epoch)
            writer.add_scalar("val/recall_at_1", val_metrics[1], epoch)
            writer.add_scalar("val/recall_at_2", val_metrics[2], epoch)
            writer.add_scalar("val/recall_at_4", val_metrics[4], epoch)
            writer.add_scalar("val/recall_at_8", val_metrics[8], epoch)
            if args.loss == "triplet":
                writer.add_scalar("train/active_fraction", mean_active, epoch)

            print(
                f"Epoch {epoch:02d}/{args.epochs} | "
                f"loss={mean_loss:.4f} | "
                f"active={mean_active:.3f} | "
                f"val R@1={val_metrics[1]:.4f} | "
                f"R@2={val_metrics[2]:.4f} | "
                f"R@4={val_metrics[4]:.4f} | "
                f"R@8={val_metrics[8]:.4f}"
            )

            if val_metrics[1] > best_recall:
                best_recall = val_metrics[1]
                best_epoch = epoch
                best_model_state = copy.deepcopy(model.state_dict())
                best_head_state = (
                    copy.deepcopy(head.state_dict()) if head is not None else None
                )

                os.makedirs("checkpoints", exist_ok=True)
                torch.save(
                    {
                        "model": best_model_state,
                        "head": best_head_state,
                        "epoch": best_epoch,
                        "val_recall_at_1": best_recall,
                        "args": vars(args),
                    },
                    f"checkpoints/cub_{args.tag}_best.pt",
                )

    # Recharger le meilleur modèle avant les évaluations finales.
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    if head is not None and best_head_state is not None:
        head.load_state_dict(best_head_state)

    # Évaluations finales : classes d'entraînement et test.
    # Le test n'est évalué qu'une seule fois, après le choix du meilleur epoch.
    train_metrics = evaluate(model, train_eval_loader, device, raw=raw)
    test_metrics = evaluate(model, test_loader, device, raw=raw)

    elapsed = (time.time() - start) / 60

    print("\n========== RÉSULTATS FINAUX ==========")
    print(f"Meilleure époque : {best_epoch}")
    print(f"Meilleur validation Recall@1 : {best_recall:.4f}")
    print("Train :", train_metrics)
    print("Test  :", test_metrics)
    print(f"Durée : {elapsed:.2f} min")

    append_csv(
        "results_cub.csv",
        {
            "tag": args.tag,
            "loss": args.loss,
            "seed": args.seed,
            "best_epoch": best_epoch,
            "val_r1": best_recall,
            "train_r1": train_metrics[1],
            "test_r1": test_metrics[1],
            "test_r2": test_metrics[2],
            "test_r4": test_metrics[4],
            "test_r8": test_metrics[8],
            "total_min": round(elapsed, 2),
        },
    )

    writer.close()


if __name__ == "__main__":
    main()
