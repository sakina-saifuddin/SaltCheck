"""SaltCheck: find salt in seismic images, show doubt, and predict its own accuracy.

Run on a Kaggle notebook with the TGS Salt data attached, GPU on, Internet on:
    !pip install -q segmentation-models-pytorch
    (then paste this whole file into a cell and run it)

Set QUICK = True first for a few-minute check that everything works.
QUICK results are NOT real results.

Data: TGS Salt Identification Challenge (Kaggle).
Models: U-Net (Ronneberger 2015), ResNet (He 2016), SegFormer (Xie 2021),
Monte Carlo dropout (Gal & Ghahramani 2016), via segmentation_models_pytorch.
"""
import json
import random
import time
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from scipy.stats import spearmanr

QUICK = False         # True = fast test run. Set to False for the real run.
SEED = 42
SIZE = 128 if QUICK else 256
EPOCHS = 2 if QUICK else 30
BATCH = 16
MC_RUNS = 5 if QUICK else 20
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT = Path("outputs_quick" if QUICK else "outputs")
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
NAMES = {"unet_scratch": "U-Net (from scratch)",
         "unet_resnet34": "U-Net + ResNet34",
         "segformer": "SegFormer (Transformer)"}


def seed_all(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------- data
def find_data():
    """Return the folder holding images/ and masks/ for the training set."""
    for root in [Path("/kaggle/input"), Path("data"), Path("/kaggle/working/tgs")]:
        for p in root.rglob("masks"):
            if (p.parent / "images").is_dir():
                return p.parent
    for z in Path("/kaggle/input").rglob("train.zip"):
        dest = Path("/kaggle/working/tgs")
        zipfile.ZipFile(z).extractall(dest)
        return find_data()
    raise FileNotFoundError("TGS data not found. Attach it to the notebook first.")


def load_image(path):
    img = Image.open(path).convert("L").resize((SIZE, SIZE), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def load_dataset():
    folder = find_data()
    ids = sorted(p.stem for p in (folder / "images").glob("*.png"))
    if QUICK:
        ids = ids[:400]
    x = np.stack([load_image(folder / "images" / f"{i}.png") for i in ids])
    y = []
    for i in ids:
        m = Image.open(folder / "masks" / f"{i}.png").resize((SIZE, SIZE), Image.NEAREST)
        a = np.asarray(m)
        a = a[..., 0] if a.ndim == 3 else a
        y.append(a > 0)
    depth_file = next(p for p in [folder / "depths.csv", folder.parent / "depths.csv",
                                  *Path("/kaggle/input").rglob("depths.csv")] if p.exists())
    depths = pd.read_csv(depth_file).set_index("id")["z"].reindex(ids).to_numpy()
    return ids, x, np.stack(y).astype(np.float32), depths


def to_input(batch):
    """(N,H,W) in 0..1 -> normalised 3-channel tensor."""
    t = torch.from_numpy(np.repeat(batch[:, None], 3, axis=1).copy())
    t = (t - torch.from_numpy(MEAN)[None, :, None, None]) / torch.from_numpy(STD)[None, :, None, None]
    return t.to(DEVICE)


# ---------------------------------------------------------------- models
def build_model(name, pretrained=True):
    import segmentation_models_pytorch as smp
    if name == "unet_scratch":
        model = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1)
    elif name == "unet_resnet34":
        model = smp.Unet("resnet34", encoder_weights="imagenet" if pretrained else None,
                         in_channels=3, classes=1)
    else:
        model = smp.Segformer("mit_b2", encoder_weights="imagenet" if pretrained else None,
                              in_channels=3, classes=1)
        # The whole Transformer is fine-tuned, with a smaller step size (see train_model).
    # Dropout before the output layer, used later for Monte Carlo dropout.
    model.segmentation_head = nn.Sequential(nn.Dropout2d(0.2), model.segmentation_head)
    return model.to(DEVICE)


def loss_fn(logits, target):
    bce = nn.functional.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits)
    inter = (p * target).sum((1, 2, 3))
    dice = (2 * inter + 1) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1)
    return bce + (1 - dice).mean()


def iou_per_image(pred, truth):
    inter = np.logical_and(pred, truth).sum((1, 2))
    union = np.logical_or(pred, truth).sum((1, 2))
    return np.where(union == 0, 1.0, inter / np.maximum(union, 1))


@torch.no_grad()
def predict(model, x):
    model.eval()
    out = [torch.sigmoid(model(to_input(x[i:i + BATCH]))).cpu().numpy()[:, 0]
           for i in range(0, len(x), BATCH)]
    return np.concatenate(out)


def train_model(name, x, y, train_idx, val_idx, tag=None):
    seed_all()
    model = build_model(name)
    # Pretrained Transformer layers take 10x smaller steps than the new decoder.
    slow = list(model.encoder.parameters()) if name == "segformer" else []
    slow_ids = {id(p) for p in slow}
    groups = [{"params": [p for p in model.parameters() if id(p) not in slow_ids]}]
    max_lr = [6e-4]
    if slow:
        groups.append({"params": slow})
        max_lr.append(6e-5)
    opt = torch.optim.AdamW(groups, lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr, epochs=EPOCHS, steps_per_epoch=max(1, len(train_idx) // BATCH))
    scaler = torch.amp.GradScaler(enabled=DEVICE == "cuda")
    best, history = -1.0, []
    path = OUT / f"{tag or name}.pt"
    for epoch in range(EPOCHS):
        model.train()
        order = np.random.permutation(train_idx)
        losses = []
        for s in range(max(1, len(order) // BATCH)):
            b = order[s * BATCH:(s + 1) * BATCH]
            bx, by = x[b].copy(), y[b].copy()
            flip = np.random.rand(len(b)) < 0.5
            bx[flip], by[flip] = bx[flip, :, ::-1], by[flip, :, ::-1]
            target = torch.from_numpy(by[:, None]).to(DEVICE)
            opt.zero_grad()
            with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                loss = loss_fn(model(to_input(bx)), target)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        val_iou = iou_per_image(predict(model, x[val_idx]) > 0.5, y[val_idx] > 0.5).mean()
        history.append({"epoch": epoch + 1, "loss": float(np.mean(losses)), "val_iou": float(val_iou)})
        print(f"{tag or name} epoch {epoch + 1}/{EPOCHS} loss {np.mean(losses):.3f} val IoU {val_iou:.3f}")
        if val_iou > best:
            best = val_iou
            torch.save(model.state_dict(), path)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    return model, history


# ---------------------------------------------------------------- doubt and self-grading
@torch.no_grad()
def analyse(model, x):
    """For each image: salt probability, doubt map, summary numbers, Transformer features."""
    model.eval()
    grabbed = {}
    hook = model.encoder.register_forward_hook(
        lambda m, i, o: grabbed.__setitem__("f", o[-1].mean((2, 3))))
    probs, doubts, stats, feats = [], [], [], []
    for i in range(0, len(x), BATCH):
        t = to_input(x[i:i + BATCH])
        model.eval()
        plain = torch.sigmoid(model(t))
        feats.append(grabbed["f"].float().cpu())
        flipped = torch.sigmoid(model(t.flip(-1))).flip(-1)
        for m in model.modules():
            if isinstance(m, (nn.Dropout, nn.Dropout2d)):
                m.train()
        runs = torch.stack([torch.sigmoid(model(t)) for _ in range(MC_RUNS)])
        mean, std = runs.mean(0), runs.std(0)
        c = mean.clamp(1e-6, 1 - 1e-6)
        entropy = -(c * c.log() + (1 - c) * (1 - c).log())
        disagree = (plain - flipped).abs()
        pred = (mean > 0.5).float()
        inter = ((runs > 0.5).float() * pred[None]).sum((2, 3, 4))
        union = (((runs > 0.5).float() + pred[None]) > 0).float().sum((2, 3, 4))
        agreement = torch.where(union > 0, inter / union.clamp(min=1), torch.ones_like(union)).mean(0)
        stats.append(torch.stack([
            entropy.mean((1, 2, 3)), std.mean((1, 2, 3)), disagree.mean((1, 2, 3)),
            1 - agreement, pred.mean((1, 2, 3))], dim=1).cpu())
        probs.append(mean[:, 0].cpu())
        doubts.append((entropy + disagree)[:, 0].cpu())
    hook.remove()
    return (torch.cat(probs).numpy(), torch.cat(doubts).numpy(),
            torch.cat(stats).numpy(), torch.cat(feats).numpy())


class QualityHead(nn.Module):
    """Small added head: Transformer features + doubt numbers -> predicted IoU."""

    def __init__(self, n_feat=512, n_stat=5):
        super().__init__()
        self.shrink = nn.Sequential(nn.LayerNorm(n_feat), nn.Linear(n_feat, 16), nn.GELU(), nn.Dropout(0.3))
        self.net = nn.Sequential(nn.Linear(16 + n_stat, 32), nn.GELU(), nn.Linear(32, 1))
        self.register_buffer("mu", torch.zeros(n_stat))
        self.register_buffer("sd", torch.ones(n_stat))

    def forward(self, feats, stats):
        z = torch.cat([self.shrink(feats), (stats - self.mu) / self.sd], dim=1)
        return torch.sigmoid(self.net(z))[:, 0]


def train_quality_head(feats, stats, ious):
    """Learn from images the segmentation model never trained on."""
    seed_all()
    f = torch.tensor(feats, dtype=torch.float32)
    s = torch.tensor(stats, dtype=torch.float32)
    t = torch.tensor(ious, dtype=torch.float32)
    n = int(0.8 * len(t))
    head = QualityHead(f.shape[1], s.shape[1])
    head.mu.copy_(s[:n].mean(0))
    head.sd.copy_(s[:n].std(0) + 1e-6)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=1e-2)
    best, state = 1e9, None
    for _ in range(300):
        head.train()
        opt.zero_grad()
        nn.functional.smooth_l1_loss(head(f[:n], s[:n]), t[:n], beta=0.1).backward()
        opt.step()
        head.eval()
        with torch.no_grad():
            val = (head(f[n:], s[n:]) - t[n:]).abs().mean().item()
        if val < best:
            best, state = val, {k: v.clone() for k, v in head.state_dict().items()}
    head.load_state_dict(state)
    return head.eval()


def review_curve(ious, order):
    """Mean IoU after an expert corrects images one by one in this order (simulated)."""
    fixed = ious[order]
    gain = np.concatenate([[0], np.cumsum(1 - fixed)])
    return ious.mean() + gain / len(ious)


# ---------------------------------------------------------------- figures
def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def fig_pipeline():
    steps = ["Seismic\nimage", "SegFormer\nfinds salt", "Doubt map\n(ask 20 times)",
             "Quality head\npredicts accuracy", "Ranked list:\ncheck these first"]
    fig, ax = plt.subplots(figsize=(15, 2.2))
    for i, s in enumerate(steps):
        ax.text(i * 3, 0, s, ha="center", va="center", fontsize=12,
                bbox=dict(boxstyle="round,pad=0.8", fc="#e8f1fb", ec="#1f4e79"))
        if i:
            ax.annotate("", (i * 3 - 1.9, 0), (i * 3 - 1.1, 0), arrowprops=dict(arrowstyle="<-"))
    ax.set_xlim(-1.5, 13.5)
    ax.set_ylim(-1, 1)
    ax.axis("off")
    save(fig, "01_pipeline")


def fig_data(x, y, depths):
    idx = np.where((y.mean((1, 2)) > 0.15) & (y.mean((1, 2)) < 0.85))[0][:4]
    fig, ax = plt.subplots(2, 4, figsize=(12, 6))
    for c, i in enumerate(idx):
        ax[0, c].imshow(x[i], cmap="gray")
        ax[1, c].imshow(x[i], cmap="gray")
        ax[1, c].contourf(y[i], levels=[0.5, 1.5], colors=["#ffb000"], alpha=0.45)
        ax[0, c].set_title(f"Seismic image (depth {depths[i]:.0f})")
        ax[1, c].set_title("Salt marked by expert")
    for a in ax.flat:
        a.axis("off")
    save(fig, "02_data_examples")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].hist(y.mean((1, 2)) * 100, bins=20, color="#1f4e79")
    ax[0].set(xlabel="Salt in image (%)", ylabel="Number of images")
    ax[1].hist(depths, bins=30, color="#1f4e79")
    ax[1].axvline(np.median(depths), color="red", label="shallow | deep split")
    ax[1].set(xlabel="Depth", ylabel="Number of images")
    ax[1].legend()
    save(fig, "03_data_statistics")


def fig_training(histories, scores):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for name, h in histories.items():
        ax[0].plot([r["epoch"] for r in h], [r["val_iou"] for r in h], label=NAMES[name])
    ax[0].set(xlabel="Training round (epoch)", ylabel="Validation IoU", title="Learning progress")
    ax[0].legend()
    bars = ax[1].bar([NAMES[n].replace(" (", "\n(").replace(" + ", "\n+ ") for n in scores],
                     [scores[n]["iou"] for n in scores], color=["#999999", "#5b9bd5", "#1f4e79"])
    ax[1].bar_label(bars, fmt="%.3f")
    ax[1].set(ylabel="Test IoU (higher is better)", ylim=(0, 1), title="Final test score")
    save(fig, "04_model_comparison")


def fig_examples(x, y, prob, doubt, ious, quality, order, name, title):
    cols = ["Seismic image", "Expert's salt", "AI's salt", "AI doubt (bright = unsure)", "AI mistakes (red)"]
    fig, ax = plt.subplots(len(order), 5, figsize=(15, 3.1 * len(order)), squeeze=False)
    for r, i in enumerate(order):
        for c in range(5):
            ax[r, c].imshow(x[i], cmap="gray")
            ax[r, c].set_xticks([])
            ax[r, c].set_yticks([])
            if r == 0:
                ax[r, c].set_title(cols[c])
        ax[r, 1].imshow(np.ma.masked_where(y[i] < 0.5, y[i]), cmap="autumn", alpha=0.5, vmin=0, vmax=1)
        ax[r, 2].imshow(np.ma.masked_where(prob[i] < 0.5, prob[i]), cmap="winter", alpha=0.5, vmin=0, vmax=1)
        ax[r, 3].imshow(doubt[i], cmap="magma", alpha=0.75, vmin=0, vmax=1)
        wrong = (prob[i] > 0.5) != (y[i] > 0.5)
        ax[r, 4].imshow(np.ma.masked_where(~wrong, wrong), cmap="Reds", vmin=0, vmax=1, alpha=0.8)
        ax[r, 0].set_ylabel(f"predicted IoU {quality[i]:.2f}\nactual IoU {ious[i]:.2f}")
    fig.suptitle(title, y=1.0)
    fig.tight_layout()
    save(fig, name)


def fig_quality(ious, quality, curves, n):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].scatter(quality, ious, s=10, alpha=0.5)
    ax[0].plot([0, 1], [0, 1], "k--", lw=1)
    ax[0].set(xlabel="Accuracy the AI predicted for itself", ylabel="Actual accuracy (IoU)",
              title="Can the AI grade itself?")
    f = np.linspace(0, 1, n + 1) * 100
    for label, c in curves.items():
        ax[1].plot(f, c, label=label)
    ax[1].set(xlabel="Images checked by expert (%)", ylabel="Average IoU after checking",
              title="Which images should be checked first? (simulated)")
    ax[1].legend()
    save(fig, "05_self_grading_and_review")


def fig_depth(depth):
    keys = [("iou", "Actual IoU"), ("predicted_iou", "Predicted IoU"), ("doubt", "Average doubt")]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
    for a, (k, label) in zip(ax, keys):
        bars = a.bar(["Shallow\n(familiar)", "Deep\n(unfamiliar)"],
                     [depth["shallow"][k], depth["deep"][k]], color=["#5b9bd5", "#c00000"])
        a.bar_label(bars, fmt="%.3f")
        a.set_title(label)
        a.margins(y=0.15)
    save(fig, "06_depth_test")


# ---------------------------------------------------------------- main
def main():
    seed_all()
    OUT.mkdir(exist_ok=True)
    print("Device:", DEVICE, "| QUICK:", QUICK)
    ids, x, y, depths = load_dataset()
    n = len(ids)
    perm = np.random.RandomState(SEED).permutation(n)
    # 60% train, 10% pick best epoch, 15% train quality head, 15% final test
    train_idx, val_idx, head_idx, test_idx = np.split(perm, [int(.6 * n), int(.7 * n), int(.85 * n)])
    fig_pipeline()
    fig_data(x, y, depths)

    results = {"quick_run": QUICK, "images": n,
               "split": {"train": len(train_idx), "val": len(val_idx),
                         "quality_head": len(head_idx), "test": len(test_idx)}}
    models, histories, scores = {}, {}, {}
    truth = y[test_idx] > 0.5
    for name in NAMES:
        start = time.time()
        models[name], histories[name] = train_model(name, x, y, train_idx, val_idx)
        minutes = (time.time() - start) / 60
        pred = predict(models[name], x[test_idx]) > 0.5
        scores[name] = {"iou": float(iou_per_image(pred, truth).mean()),
                        "pixel_accuracy": float((pred == truth).mean()),
                        "training_minutes": round(minutes, 1)}
        print(name, scores[name])
    results["models"] = scores
    fig_training(histories, scores)

    seg = models["segformer"]
    prob_h, _, stat_h, feat_h = analyse(seg, x[head_idx])
    head = train_quality_head(feat_h, stat_h, iou_per_image(prob_h > 0.5, y[head_idx] > 0.5))
    torch.save(head.state_dict(), OUT / "quality_head.pt")

    start = time.time()
    prob, doubt, stat, feat = analyse(seg, x[test_idx])
    seconds_per_1000 = (time.time() - start) / len(test_idx) * 1000
    ious = iou_per_image(prob > 0.5, truth)
    with torch.no_grad():
        quality = head(torch.tensor(feat), torch.tensor(stat)).numpy()

    curves = {"Quality head (ours)": review_curve(ious, np.argsort(quality)),
              "Doubt only": review_curve(ious, np.argsort(-stat[:, 3])),
              "Random order": ious.mean() + np.linspace(0, 1, len(ious) + 1) * (1 - ious.mean()),
              "Best possible": review_curve(ious, np.argsort(ious))}
    k = int(0.2 * len(ious))
    bad = ious < 0.5
    results["self_grading"] = {
        "mean_iou_with_mc_dropout": float(ious.mean()),
        "predicted_vs_actual_error": float(np.abs(quality - ious).mean()),
        "error_if_always_guessing_average": float(np.abs(
            iou_per_image(prob_h > 0.5, y[head_idx] > 0.5).mean() - ious).mean()),
        "rank_correlation": float(spearmanr(quality, ious)[0]),
        "iou_after_checking_20pct": {name: float(c[k]) for name, c in curves.items()},
        "bad_images_total": int(bad.sum()),
        "bad_images_caught_in_first_20pct": int(bad[np.argsort(quality)[:k]].sum()),
        "analysis_seconds_per_1000_images": round(seconds_per_1000, 1),
    }
    fig_quality(ious, quality, curves, len(ious))

    tx, ty = x[test_idx], y[test_idx]
    salty = np.where((ty.mean((1, 2)) > 0.05) & (ty.mean((1, 2)) < 0.95))[0]
    typical = np.random.RandomState(1).choice(salty, min(4, len(salty)), replace=False)
    fig_examples(tx, ty, prob, doubt, ious, quality, typical, "07_examples_random",
                 "Randomly chosen test images")
    fig_examples(tx, ty, prob, doubt, ious, quality, np.argsort(quality)[:4],
                 "08_examples_check_first", "Images the AI says to CHECK FIRST")
    missed = np.argsort(ious - quality)[:3]
    fig_examples(tx, ty, prob, doubt, ious, quality, missed, "09_examples_failures",
                 "Failures: AI was more confident than it should have been")

    # Depth test: learn only from shallow images, then meet deeper ones.
    cut = np.median(depths)
    sh_train = train_idx[depths[train_idx] <= cut]
    sh_val = val_idx[depths[val_idx] <= cut]
    model_d, _ = train_model("segformer", x, y, sh_train, sh_val, tag="segformer_shallow")
    sh_head = head_idx[depths[head_idx] <= cut]
    p_h, _, s_h, f_h = analyse(model_d, x[sh_head])
    head_d = train_quality_head(f_h, s_h, iou_per_image(p_h > 0.5, y[sh_head] > 0.5))
    results["depth_test"] = {}
    for label, mask in [("shallow", depths[test_idx] <= cut), ("deep", depths[test_idx] > cut)]:
        part = test_idx[mask]
        p, _, s, f = analyse(model_d, x[part])
        with torch.no_grad():
            q = head_d(torch.tensor(f), torch.tensor(s)).numpy()
        results["depth_test"][label] = {
            "images": len(part), "iou": float(iou_per_image(p > 0.5, y[part] > 0.5).mean()),
            "predicted_iou": float(q.mean()), "doubt": float(s[:, 0].mean())}
    fig_depth(results["depth_test"])

    pd.DataFrame({"id": np.array(ids)[test_idx], "predicted_iou": quality,
                  "actual_iou": ious}).sort_values("predicted_iou").to_csv(
        OUT / "review_priority.csv", index=False)
    pd.DataFrame(scores).T.to_csv(OUT / "model_scores.csv")
    (OUT / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    zipfile_path = f"{OUT}_for_poster.zip"
    with zipfile.ZipFile(zipfile_path, "w") as z:
        for p in OUT.iterdir():
            if p.suffix in {".png", ".csv", ".json"}:
                z.write(p, p.name)
    print("Figures and numbers are in", zipfile_path)


if __name__ == "__main__":
    main()
