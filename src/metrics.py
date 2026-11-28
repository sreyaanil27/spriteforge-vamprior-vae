"""
Quantitative metrics for the baseline-vs-VampPrior comparison.

Primary metrics
---------------
test_nll        : negative log-likelihood (Bernoulli recon + MC KL) on the test
                  set, in nats/image. Lower is better. Importance-weighted with
                  K samples for a tighter bound.
prior_gap_mmd   : Maximum Mean Discrepancy (RBF kernel) between samples drawn
                  from the model prior p(z) and samples from the *aggregated
                  posterior* q(z)=(1/N) sum q(z|x_n). THIS is the direct
                  measurement of the prior-hole problem: a large gap means the
                  prior places mass where the data never lives. Lower is better.
sample quality  : confidence + coverage from the frozen sprite classifier
                  (see classifier.py). Higher is better.

FID is provided as an OPTIONAL extra (needs torchvision InceptionV3 weights);
it degrades gracefully to None if the weights cannot be fetched.
"""

from __future__ import annotations
import math
import numpy as np
import torch


# --------------------------------------------------------------------------- #
# Test NLL (importance-weighted lower bound)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def test_nll(model, loader, device, k=8):
    import torch.nn.functional as F
    from models import _log_normal_diag
    model.eval()
    total, n = 0.0, 0
    for x, _ in loader:
        x = x.to(device)
        mu, logvar = model.encoder(x)
        logws = []
        for _ in range(k):
            z = model.reparam(mu, logvar)
            logits = model.decoder(z)
            log_px_z = -F.binary_cross_entropy_with_logits(
                logits, x, reduction="none").flatten(1).sum(1)
            log_pz = model.log_prior(z)
            log_qz = _log_normal_diag(z, mu, logvar)
            logws.append(log_px_z + log_pz - log_qz)
        logws = torch.stack(logws, 1)                       # (B, K)
        iw = torch.logsumexp(logws, 1) - math.log(k)        # (B,)
        total += (-iw).sum().item()
        n += len(x)
    return total / n


# --------------------------------------------------------------------------- #
# Prior-hole metric: MMD(prior samples, aggregated-posterior samples)
# --------------------------------------------------------------------------- #
def _rbf_mmd2(X, Y, sigmas=(1.0, 2.0, 4.0, 8.0)):
    def _k(A, B):
        d = torch.cdist(A, B) ** 2
        return sum(torch.exp(-d / (2 * s * s)) for s in sigmas) / len(sigmas)
    return _k(X, X).mean() + _k(Y, Y).mean() - 2 * _k(X, Y).mean()


@torch.no_grad()
def prior_gap_mmd(model, loader, device, n=2000):
    """Sample latents from p(z) and from the aggregated posterior, measure MMD."""
    model.eval()
    agg = []
    for x, _ in loader:
        x = x.to(device)
        mu, logvar = model.encoder(x)
        agg.append(model.reparam(mu, logvar))
        if sum(a.size(0) for a in agg) >= n:
            break
    agg = torch.cat(agg)[:n]
    pri = model.sample_prior(agg.size(0), device)
    return _rbf_mmd2(pri, agg).item()


# --------------------------------------------------------------------------- #
# Generated samples helper
# --------------------------------------------------------------------------- #
@torch.no_grad()
def frechet_sprite_distance(clf, real_loader, model, device, n=1000):
    """Frechet distance (FID formula) computed in the frozen sprite-classifier's
    feature space instead of ImageNet-Inception's. Self-contained, no download,
    and domain-appropriate for 32x32 pixel-art. Lower is better."""
    clf.eval()

    def feats_of(imgs):
        return clf.features(imgs).cpu()

    reals = []
    for x, _ in real_loader:
        reals.append(feats_of(x.to(device)))
        if sum(r.size(0) for r in reals) >= n:
            break
    reals = torch.cat(reals)[:n]
    fakes = feats_of(generate(model, n, device))

    def stats(f):
        mu = f.mean(0)
        fc = f - mu
        cov = fc.t() @ fc / (f.size(0) - 1)
        return mu, cov

    m1, c1 = stats(reals)
    m2, c2 = stats(fakes)
    import scipy.linalg
    covmean = scipy.linalg.sqrtm((c1 @ c2).numpy())
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    covmean = torch.tensor(covmean, dtype=torch.float32)
    fsd = ((m1 - m2) ** 2).sum() + torch.trace(c1 + c2 - 2 * covmean)
    return float(fsd)


@torch.no_grad()
def generate(model, n, device):
    model.eval()
    z = model.sample_prior(n, device)
    return model.decoder(z).sigmoid()        # (n, 3, H, W) in [0, 1]


# --------------------------------------------------------------------------- #
# Optional FID (graceful fallback)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def try_fid(model, real_loader, device, n=1000):
    try:
        from torchvision.models import inception_v3, Inception_V3_Weights
        import torch.nn.functional as F
        net = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1,
                           aux_logits=True).to(device).eval()
        net.fc = torch.nn.Identity()

        def feats(imgs):
            imgs = F.interpolate(imgs, size=299, mode="bilinear",
                                 align_corners=False)
            mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
            return net((imgs - mean) / std).cpu()

        reals = []
        for x, _ in real_loader:
            reals.append(feats(x.to(device)))
            if sum(r.size(0) for r in reals) >= n:
                break
        reals = torch.cat(reals)[:n]
        fakes = feats(generate(model, n, device))

        def stats(f):
            mu = f.mean(0)
            fc = f - mu
            cov = fc.t() @ fc / (f.size(0) - 1)
            return mu, cov
        m1, c1 = stats(reals)
        m2, c2 = stats(fakes)
        import scipy.linalg
        covmean = scipy.linalg.sqrtm((c1 @ c2).numpy())
        if covmean.dtype.kind == "c":
            covmean = covmean.real
        covmean = torch.tensor(covmean, dtype=torch.float32)
        fid = ((m1 - m2) ** 2).sum() + torch.trace(c1 + c2 - 2 * covmean)
        return float(fid)
    except Exception as e:                      # offline / weights missing
        print(f"  [FID skipped: {type(e).__name__}: {e}]")
        return None
