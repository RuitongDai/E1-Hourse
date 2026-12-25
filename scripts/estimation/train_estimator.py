"""Train a history estimator. Run with the training environment, independently of PPO."""

import argparse
import csv
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from e1_hourse.payload_estimation.data.dataset import (
    DEFAULT_DATA,
    load,
    metrics,
    windows,
)
from e1_hourse.payload_estimation.neural.model import GRUEstimator
from torch.nn.functional import smooth_l1_loss


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--output", type=Path, default=Path("logs/estimation/gru/v1"))
    ap.add_argument("--history-length", type=int, default=25)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--stride", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=714)
    ap.add_argument("--device", default="cpu")
    ap.add_argument(
        "--no-ff", action="store_true", help="Mask previous feedforward in both training and deployment"
    )
    args = ap.parse_args()
    if min(args.history_length, args.stride, args.batch_size, args.epochs) < 1:
        ap.error("Positive history, stride, batch size and epochs required")
    if args.history_length > 50:
        ap.error("History length exceeds the 50-frame stationary window")
    torch.manual_seed(args.seed)
    groups, sig = load(args.dataset)
    maximum = sig["max_mass"]
    args.output.mkdir(parents=True, exist_ok=False)
    data = {}
    for key, rows in groups.items():
        x, y, moving = windows(rows, args.history_length, args.stride)
        data[key] = (torch.from_numpy(x).to(args.device), torch.from_numpy(y).to(args.device), moving)
    train, y, _ = data["train"]
    model = GRUEstimator().to(args.device)
    model.mean.copy_(train.mean((0, 1)))
    model.scale.copy_(1 / train.std((0, 1), unbiased=False).clamp_min(1e-4))
    if args.no_ff:
        model.scale[-26:] = 0
    optim = torch.optim.AdamW(model.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, args.epochs, eta_min=0.00015)

    @torch.no_grad()
    def evaluate(key):
        model.eval()
        x, truth, moving = data[key]
        pred = torch.cat([model(chunk)[:, 0] for chunk in x.split(512)]) * maximum
        err = (pred - truth).cpu().numpy()
        return {
            name: metrics(part)
            for name, part in [("all", err), ("static", err[~moving]), ("moving", err[moving])]
            if len(part)
        }

    best = float("inf")
    meta = {"signature": sig, "history": args.history_length, "no_ff": args.no_ff}
    (args.output / "args.json").write_text(json.dumps(vars(args), default=str, indent=2))
    with (args.output / "epochs.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "train_huber", "validation_mae_kg"])
        for epoch in range(1, args.epochs + 1):
            model.train()
            total = 0.0
            for ids in torch.randperm(len(train), device=args.device).split(args.batch_size):
                loss = smooth_l1_loss(model(train[ids])[:, 0], y[ids] / maximum, beta=0.05)
                optim.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optim.step()
                total += loss.item() * len(ids)
            schedule.step()
            score = evaluate("validation")["all"]["mae_kg"]
            writer.writerow([epoch, total / len(train), score])
            stream.flush()
            print(f"{epoch}: validation MAE {score:.3f} kg")
            state = {"model": model.state_dict(), "meta": meta, "epoch": epoch}
            if score < best:
                best = score
                torch.save(state, args.output / "best.pt")
            if epoch == args.epochs:
                torch.save(state, args.output / "last.pt")
    saved = torch.load(args.output / "best.pt", map_location=args.device, weights_only=True)
    model.load_state_dict(saved["model"])
    report = {"best_epoch": saved["epoch"], "validation": evaluate("validation"), "test": evaluate("test")}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
