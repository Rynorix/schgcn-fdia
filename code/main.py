"""Train SCHGCN or evaluate a saved checkpoint."""
import argparse
from pathlib import Path

import torch
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from model import SCHGCN

ROOT = Path(__file__).resolve().parents[1]
BATCH = 64


def split(folder, name):
    with np.load(folder / f"{name}.npz") as data:
        x = torch.tensor(data["x"], dtype=torch.float32)
        y = torch.tensor(data["y"].reshape(-1), dtype=torch.long)
    if x.shape != (len(y), 57, 4) or set(y.tolist()) != {0, 1}:
        raise ValueError(f"Expected {name} to contain 57 buses, four channels and both classes")
    return x, y


def forward(model, graph, x):
    index, attr = graph
    ids = torch.arange(len(x), device=index.device)
    offset = ids.repeat_interleave(index.shape[1])
    edges = index.repeat(1, len(x)) + torch.stack(
        [offset * x.shape[1], offset * len(attr)])
    return model(x.to(index.device).flatten(0, 1), edges,
                 ids.repeat_interleave(x.shape[1]), attr.repeat(len(x), 1))


@torch.inference_mode()
def predict(model, graph, x):
    model.eval()
    return torch.cat([forward(model, graph, batch).cpu() for batch in x.split(BATCH)])


def train(args, graph, device):
    x, y = split(args.data, "train")
    vx, vy = split(args.data, "val")
    context = np.load(args.data / "social_context.npy")
    if context.shape != (57, 10):
        raise ValueError("Expected social_context.npy of shape (57, 10)")
    v, e = graph[0].cpu().numpy()
    means = np.stack([context[v[e == j]].mean(0) for j in range(len(graph[1]))])
    np.testing.assert_allclose(means, graph[1].cpu().numpy(), atol=1e-6)
    torch.manual_seed(args.seed)
    model = SCHGCN(context).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=.5, patience=10)
    generator = torch.Generator().manual_seed(args.seed)
    torch.manual_seed(args.seed + 10000)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.
        for ids in torch.randperm(len(y), generator=generator).split(BATCH):
            opt.zero_grad(set_to_none=True)
            logits = forward(model, graph, x[ids])
            loss = torch.nn.functional.cross_entropy(logits, y[ids].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            total += loss.item() * len(ids)
        logits = predict(model, graph, vx)
        val_loss = torch.nn.functional.cross_entropy(logits, vy).item()
        scheduler.step(val_loss)
        print(f"Epoch {epoch}/{args.epochs}  train={total/len(y):.6f}  val={val_loss:.6f}", flush=True)

    scores = logits.softmax(1)[:, 1].numpy()
    _, threshold = max((f1_score(vy.numpy(), scores >= t), t)
                       for t in (.1, .2, .3, .4, .5, .6, .7, .8, .9))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        torch.save(dict(model=model.state_dict(), threshold=threshold, epoch=args.epochs,
                        seed=args.seed, val_loss=val_loss), stream)
    print(f"Saved {args.output}")
    return model, threshold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--train", action="store_true")
    mode.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/SCHGCN.pt")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=ROOT / "checkpoints/trained.pt")
    args = parser.parse_args()
    if args.train:
        if args.epochs < 1 or args.output.exists():
            parser.error("Use positive --epochs and a new --output path.")
        for name in ("train.npz", "val.npz", "social_context.npy"):
            if not (args.data / name).is_file():
                parser.error(f"Missing {args.data / name}. ")

    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Only the static graph is needed before fitting. No test observations are read.
    graph_path = args.data / "graph.npz"
    if not graph_path.exists():
        graph_path = ROOT / "data/test.npz"
    with np.load(graph_path) as data:
        graph = (torch.as_tensor(data["hyperedge_index"], dtype=torch.long, device=device),
                 torch.as_tensor(data["hyperedge_attr"], dtype=torch.float32, device=device))
    if args.train:
        model, threshold = train(args, graph, device)
    else:
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model = SCHGCN(state["model"]["revision_context"])
        model.load_state_dict(state["model"])
        model.to(device)
        threshold = state.get("threshold", .1)

    x, y = split(args.data, "test")
    scores = predict(model, graph, x).softmax(1)[:, 1].numpy()
    labels = scores >= threshold
    print(f"Threshold: {threshold}")
    for name, metric in [("Accuracy", accuracy_score), ("Precision", precision_score),
                         ("Recall", recall_score), ("F1", f1_score)]:
        value = metric(y.numpy(), labels, zero_division=0) if metric is precision_score else metric(y.numpy(), labels)
        print(f"{name}: {value:.7f}")
    print(f"AUC: {roc_auc_score(y.numpy(), scores):.7f}")


if __name__ == "__main__":
    main()
