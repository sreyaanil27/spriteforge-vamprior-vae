"""
Training loop shared by both models.  Identical optimiser, schedule, and KL
(beta) warm-up are used for the baseline and the VampPrior model so the only
difference is the prior.
"""

from __future__ import annotations
import time
import torch


def beta_at(epoch, warmup, beta_max=1.0):
    """Linear KL warm-up from 0 -> beta_max over `warmup` epochs."""
    if warmup <= 0:
        return beta_max
    return beta_max * min(1.0, (epoch + 1) / warmup)


def train_model(model, train_loader, val_loader, device,
                epochs=40, lr=1e-3, warmup=10, beta_max=1.0, log_every=5,
                verbose=True):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    history = {"epoch": [], "train_loss": [], "val_elbo": [],
               "val_recon": [], "val_kl": [], "beta": []}
    t0 = time.time()

    for ep in range(epochs):
        model.train()
        beta = beta_at(ep, warmup, beta_max)
        run = 0.0
        for x, _ in train_loader:
            x = x.to(device)
            opt.zero_grad()
            loss, _ = model.loss(x, beta=beta)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            run += loss.item() * len(x)
        sched.step()
        train_loss = run / len(train_loader.dataset)

        # validation (beta=1 for a comparable ELBO)
        model.eval()
        with torch.no_grad():
            ve = vr = vk = 0.0
            for x, _ in val_loader:
                x = x.to(device)
                _, c = model.loss(x, beta=1.0)
                ve += c["elbo"] * len(x)
                vr += c["recon"] * len(x)
                vk += c["kl"] * len(x)
            n = len(val_loader.dataset)
            ve, vr, vk = ve / n, vr / n, vk / n

        history["epoch"].append(ep)
        history["train_loss"].append(train_loss)
        history["val_elbo"].append(ve)
        history["val_recon"].append(vr)
        history["val_kl"].append(vk)
        history["beta"].append(beta)

        if verbose and (ep % log_every == 0 or ep == epochs - 1):
            print(f"    [{model.name:9s}] ep {ep:3d}/{epochs} "
                  f"train {train_loss:8.1f} | val ELBO {ve:8.1f} "
                  f"recon {vr:7.1f} KL {vk:6.2f} (beta {beta:.2f})")

    history["train_time_s"] = time.time() - t0
    return history
