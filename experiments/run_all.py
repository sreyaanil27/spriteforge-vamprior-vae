"""
End-to-end benchmark: trains the baseline VAE and the VampPrior VAE under
identical settings, computes all metrics, and writes results + figures to
results/.

Usage:
    python experiments/run_all.py                # full run (default config)
    python experiments/run_all.py --quick        # small/fast smoke run

Outputs (in results/):
    metrics.json                 all numbers
    results_table.md             markdown comparison table
    samples_baseline.png         prior samples, baseline
    samples_vampprior.png        prior samples, VampPrior
    recon_baseline.png           test reconstructions, baseline
    recon_vampprior.png          test reconstructions, VampPrior
    curves.png                   training ELBO curves
    latent_pca.png               prior vs aggregated-posterior in latent space
    ckpt_baseline.pt / ckpt_vampprior.pt
"""

from __future__ import annotations
import os, sys, json, argparse
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "src"))

from dataset import get_loaders, ITEM_TYPES, NUM_CLASSES          # noqa: E402
from models import build_model                                     # noqa: E402
from train import train_model                                      # noqa: E402
from metrics import (test_nll, prior_gap_mmd, generate, try_fid,   # noqa: E402
                     frechet_sprite_distance)
from classifier import (train_classifier, classifier_accuracy,     # noqa: E402
                        sample_quality, hole_rate, confidences)
from utils import set_seed, get_device, to_grid, save_ckpt         # noqa: E402

RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)


def config(quick: bool):
    if quick:
        return dict(n_per_class=250, epochs=8, warmup=3, latent=16,
                    n_pseudo=32, batch=128, clf_epochs=6, fid=False)
    return dict(n_per_class=1500, epochs=45, warmup=10, latent=32,
                n_pseudo=100, batch=128, clf_epochs=10, fid=True)


def save_samples(model, device, path, n=64, title=""):
    imgs = generate(model, n, device)
    plt.figure(figsize=(6, 6))
    plt.imshow(to_grid(imgs, nrow=8)); plt.axis("off"); plt.title(title)
    plt.tight_layout(); plt.savefig(path, dpi=110, bbox_inches="tight"); plt.close()


def save_recon(model, test_loader, device, path, n=16, title=""):
    model.eval()
    x, _ = next(iter(test_loader))
    x = x[:n].to(device)
    with torch.no_grad():
        logits, *_ = model(x)
        xr = logits.sigmoid()
    row = torch.cat([x, xr], 0)
    plt.figure(figsize=(8, 2.4))
    plt.imshow(to_grid(row, nrow=n)); plt.axis("off")
    plt.title(f"{title}  (top: input, bottom: reconstruction)")
    plt.tight_layout(); plt.savefig(path, dpi=110, bbox_inches="tight"); plt.close()


def save_latent_pca(models, test_loader, device, path):
    """Project prior samples and aggregated-posterior samples to 2-D (PCA fit on
    the aggregated posterior) to *visualise* the prior hole."""
    from sklearn.decomposition import PCA
    fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 5))
    if len(models) == 1:
        axes = [axes]
    for ax, (label, m) in zip(axes, models.items()):
        m.eval()
        agg = []
        with torch.no_grad():
            for x, _ in test_loader:
                x = x.to(device)
                mu, logvar = m.encoder(x)
                agg.append(m.reparam(mu, logvar).cpu())
        agg = torch.cat(agg).numpy()
        pri = m.sample_prior(len(agg), device).detach().cpu().numpy()
        pca = PCA(n_components=2).fit(agg)
        a2, p2 = pca.transform(agg), pca.transform(pri)
        ax.scatter(a2[:, 0], a2[:, 1], s=4, alpha=0.3, label="aggregated posterior q(z)")
        ax.scatter(p2[:, 0], p2[:, 1], s=4, alpha=0.3, label="prior samples p(z)")
        ax.set_title(label); ax.legend(loc="upper right", fontsize=8)
        ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    plt.suptitle("Prior vs aggregated posterior (PCA). "
                 "Prior mass outside the blue cloud = the 'holes'.")
    plt.tight_layout(); plt.savefig(path, dpi=110, bbox_inches="tight"); plt.close()


def save_conf_hist(conf_hist, path):
    plt.figure(figsize=(7, 4.5))
    for label, c in conf_hist.items():
        plt.hist(c, bins=25, range=(0, 1), alpha=0.55, label=label, density=True)
    plt.axvline(0.70, ls="--", color="k", lw=1, label="hole threshold (0.70)")
    plt.xlabel("classifier confidence on prior sample (max-softmax)")
    plt.ylabel("density")
    plt.title("Prior-sample recognisability — left of the line = 'hole' samples")
    plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=110, bbox_inches="tight"); plt.close()


def save_curves(histories, path):
    plt.figure(figsize=(7, 4.5))
    for label, h in histories.items():
        plt.plot(h["epoch"], h["val_elbo"], label=f"{label} (val ELBO)")
    plt.xlabel("epoch"); plt.ylabel("validation ELBO (nats, higher=better)")
    plt.legend(); plt.title("Training curves"); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=110, bbox_inches="tight"); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = config(args.quick)
    set_seed(args.seed)
    device = get_device()
    print(f"Device: {device} | config: {cfg}")

    train_loader, val_loader, test_loader = get_loaders(
        batch_size=cfg["batch"], n_per_class=cfg["n_per_class"], seed=args.seed)
    print(f"Data: train={len(train_loader.dataset)} "
          f"val={len(val_loader.dataset)} test={len(test_loader.dataset)}")

    # ---- frozen evaluation classifier ---- #
    print("Training evaluation classifier ...")
    clf = train_classifier(train_loader, device, n_classes=NUM_CLASSES,
                           epochs=cfg["clf_epochs"], lr=2e-3)
    clf_acc = classifier_accuracy(clf, test_loader, device)
    print(f"  classifier test accuracy: {clf_acc:.3f}")

    histories, models, metrics, conf_hist = {}, {}, {}, {}
    for kind in ["baseline", "vampprior"]:
        print(f"\n=== Training {kind} ===")
        set_seed(args.seed)                       # same init stream per model
        m = build_model(kind, latent_dim=cfg["latent"],
                        n_pseudo=cfg["n_pseudo"])
        if m.name == "vampprior":
            # data-dependent pseudo-input initialisation (Tomczak & Welling 2018)
            xs, got = [], 0
            for x, _ in train_loader:
                xs.append(x); got += len(x)
                if got >= cfg["n_pseudo"]:
                    break
            m.init_pseudo_from_data(torch.cat(xs).to(device))
        h = train_model(m, train_loader, val_loader, device,
                        epochs=cfg["epochs"], warmup=cfg["warmup"])
        histories[m.name] = h
        models[m.name] = m
        save_ckpt(m, os.path.join(RESULTS, f"ckpt_{m.name}.pt"),
                  meta={"config": cfg, "seed": args.seed})

        print(f"  evaluating {kind} ...")
        nll = test_nll(m, test_loader, device, k=8)
        gap = prior_gap_mmd(m, test_loader, device, n=2000)
        samples = generate(m, 1000, device)
        conf, cov = sample_quality(clf, samples, n_classes=NUM_CLASSES)
        hr = hole_rate(clf, samples, thresh=0.70)
        fsd = frechet_sprite_distance(clf, test_loader, m, device, n=1000)
        fid = try_fid(m, test_loader, device, n=1000) if cfg["fid"] else None
        conf_hist[m.name] = confidences(clf, samples)
        metrics[m.name] = {
            "test_nll_nats": round(nll, 2),
            "frechet_sprite_distance": round(fsd, 3),
            "hole_rate": round(hr, 4),
            "sample_confidence": round(conf, 4),
            "mode_coverage": round(cov, 4),
            "prior_gap_mmd_latent": round(gap, 5),   # secondary diagnostic only
            "fid_inception": (round(fid, 2) if fid is not None else None),
            "val_elbo_final": round(h["val_elbo"][-1], 2),
            "train_time_s": round(h["train_time_s"], 1),
            "params": sum(p.numel() for p in m.parameters()),
        }
        save_samples(m, device, os.path.join(RESULTS, f"samples_{m.name}.png"),
                     title=f"{m.name}: samples from prior p(z)")
        save_recon(m, test_loader, device,
                   os.path.join(RESULTS, f"recon_{m.name}.png"), title=m.name)

    save_curves(histories, os.path.join(RESULTS, "curves.png"))
    save_conf_hist(conf_hist, os.path.join(RESULTS, "confidence_hist.png"))
    try:
        save_latent_pca(models, test_loader, device,
                        os.path.join(RESULTS, "latent_pca.png"))
    except Exception as e:
        print(f"  [PCA figure skipped: {e}]")

    # ---- write results ---- #
    out = {"config": cfg, "seed": args.seed,
           "classifier_test_acc": round(clf_acc, 4),
           "item_types": ITEM_TYPES, "metrics": metrics}
    with open(os.path.join(RESULTS, "metrics.json"), "w") as f:
        json.dump(out, f, indent=2)

    write_table(metrics, clf_acc)
    print("\nDone. Results written to results/")
    print(json.dumps(metrics, indent=2))


def write_table(metrics, clf_acc):
    b, v = metrics["baseline"], metrics["vampprior"]

    def better(key, lower=True):
        bv, vv = b[key], v[key]
        if bv is None or vv is None:
            return ""
        win = (vv < bv) if lower else (vv > bv)
        if abs(vv - bv) < 1e-9:
            return "tie"
        return "VampPrior" if win else "baseline"

    rows = [
        ("**Frechet Sprite Distance** (lower better)", b["frechet_sprite_distance"], v["frechet_sprite_distance"], better("frechet_sprite_distance", True)),
        ("**Hole rate** — % unrecognisable prior samples (lower better)", b["hole_rate"], v["hole_rate"], better("hole_rate", True)),
        ("Sample confidence (higher better)", b["sample_confidence"], v["sample_confidence"], better("sample_confidence", False)),
        ("Mode coverage 0-1 (higher better)", b["mode_coverage"], v["mode_coverage"], better("mode_coverage", False)),
        ("Test NLL (nats/img, lower better)", b["test_nll_nats"], v["test_nll_nats"], better("test_nll_nats", True)),
        ("Final val ELBO (higher better)", b["val_elbo_final"], v["val_elbo_final"], better("val_elbo_final", False)),
        ("FID (Inception, lower better)", b["fid_inception"], v["fid_inception"], better("fid_inception", True)),
        ("Latent MMD gap (secondary diagnostic*)", b["prior_gap_mmd_latent"], v["prior_gap_mmd_latent"], better("prior_gap_mmd_latent", True)),
        ("Params", f"{b['params']:,}", f"{v['params']:,}", ""),
        ("Train time (s)", b["train_time_s"], v["train_time_s"], ""),
    ]
    lines = [
        "# SpriteForge — Benchmark Results\n",
        f"Evaluation sprite-classifier test accuracy: **{clf_acc:.3f}** "
        "(used for sample-quality metrics).\n",
        "| Metric | Baseline VAE | VampPrior VAE | Winner |",
        "|---|---|---|---|",
    ]
    for name, bv, vv, win in rows:
        lines.append(f"| {name} | {bv} | {vv} | {win} |")
    lines.append("")
    lines.append(
        "\\*Latent MMD compares prior samples to the aggregated posterior in "
        "*latent* space. Because a standard VAE's KL term pulls its posterior "
        "toward N(0, I), the baseline attains a tiny latent MMD *by construction* "
        "even when its decoded samples are poor. It is therefore reported only as "
        "a secondary diagnostic; the prior-hole effect is measured in **decoded** "
        "space by Frechet Sprite Distance and hole rate.")
    with open(os.path.join(RESULTS, "results_table.md"), "w") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
