"""
VAE models for the SpriteForge project.

Two models share an identical convolutional encoder/decoder so that any
difference in generation quality is attributable *only* to the prior:

  * VAE          -- standard isotropic Gaussian prior p(z) = N(0, I)   [baseline]
  * VampVAE      -- VampPrior  p(z) = (1/K) sum_k q(z | u_k)           [improved]

VampPrior (Tomczak & Welling, "VAE with a VampPrior", AISTATS 2018) replaces the
fixed N(0, I) prior with a mixture of the variational posterior evaluated at K
learnable "pseudo-inputs" u_k.  Because the prior is coupled to the encoder, it
tracks the aggregated posterior and removes the low-density "holes" that a fixed
Gaussian leaves between data modes -> much better prior samples.

The ONLY functional difference between the two classes is `log_prior(z)` and the
way the KL term is computed; everything else is inherited.
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Shared building blocks
# --------------------------------------------------------------------------- #
def _log_normal_diag(z, mean, logvar):
    """Log-density of a diagonal Gaussian, summed over the latent dim.
    Broadcasts: z (..., D), mean/logvar (..., D) -> (...)."""
    return (-0.5 * (logvar + math.log(2 * math.pi)
                    + (z - mean) ** 2 / logvar.exp())).sum(-1)


class Encoder(nn.Module):
    def __init__(self, latent_dim=32, ch=3, img=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.SiLU(),   # 16
            nn.Conv2d(32, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.SiLU(),   # 8
            nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.SiLU(), # 4
        )
        self.flat = 128 * (img // 8) * (img // 8)
        self.fc_mu = nn.Linear(self.flat, latent_dim)
        self.fc_lv = nn.Linear(self.flat, latent_dim)

    def forward(self, x):
        h = self.net(x).flatten(1)
        mu = self.fc_mu(h)
        logvar = self.fc_lv(h).clamp(-8, 8)   # numerical safety
        return mu, logvar


class Decoder(nn.Module):
    def __init__(self, latent_dim=32, ch=3, img=32):
        super().__init__()
        self.img = img
        self.fc = nn.Linear(latent_dim, 128 * (img // 8) * (img // 8))
        self.net = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.SiLU(),  # 8
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.SiLU(),   # 16
            nn.ConvTranspose2d(32, ch, 4, 2, 1),                                   # 32
        )

    def forward(self, z):
        h = self.fc(z).view(z.size(0), 128, self.img // 8, self.img // 8)
        return self.net(h)              # logits for a Bernoulli likelihood


# --------------------------------------------------------------------------- #
# Baseline VAE  (N(0, I) prior)
# --------------------------------------------------------------------------- #
class VAE(nn.Module):
    name = "baseline"

    def __init__(self, latent_dim=32, ch=3, img=32):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = Encoder(latent_dim, ch, img)
        self.decoder = Decoder(latent_dim, ch, img)

    # -- prior -------------------------------------------------------------- #
    def log_prior(self, z):
        return _log_normal_diag(z, torch.zeros_like(z), torch.zeros_like(z))

    def sample_prior(self, n, device):
        return torch.randn(n, self.latent_dim, device=device)

    # -- core --------------------------------------------------------------- #
    @staticmethod
    def reparam(mu, logvar):
        std = (0.5 * logvar).exp()
        return mu + std * torch.randn_like(std)

    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = self.reparam(mu, logvar)
        logits = self.decoder(z)
        return logits, mu, logvar, z

    def loss(self, x, beta=1.0):
        """Return (loss, dict of components). Reconstruction = Bernoulli NLL."""
        logits, mu, logvar, z = self(x)
        # negative log-likelihood of Bernoulli, summed over pixels, mean over batch
        recon = F.binary_cross_entropy_with_logits(
            logits, x, reduction="none").flatten(1).sum(1)
        # KL(q(z|x) || p(z)) via Monte Carlo (works for any prior)
        log_q = _log_normal_diag(z, mu, logvar)
        log_p = self.log_prior(z)
        kl = log_q - log_p
        loss = (recon + beta * kl).mean()
        return loss, {"recon": recon.mean().item(),
                      "kl": kl.mean().item(),
                      "elbo": -(recon + kl).mean().item()}


# --------------------------------------------------------------------------- #
# Improved VAE  (VampPrior)
# --------------------------------------------------------------------------- #
class VampVAE(VAE):
    name = "vampprior"

    def __init__(self, latent_dim=32, ch=3, img=32, n_pseudo=64):
        super().__init__(latent_dim, ch, img)
        self.n_pseudo = n_pseudo
        self.ch, self.img = ch, img
        # Learnable pseudo-inputs, initialised as mild noise around mid-grey.
        # (Replaced by data-dependent init when init_pseudo_from_data is called,
        #  as recommended in Tomczak & Welling 2018.)
        self.pseudo = nn.Parameter(0.5 + 0.05 * torch.randn(n_pseudo, ch, img, img))

    @torch.no_grad()
    def init_pseudo_from_data(self, imgs):
        """Data-dependent init: seed each pseudo-input with a real example.
        imgs: (>=n_pseudo, ch, img, img) in [0, 1]. Strongly improves mode
        coverage of the learned prior."""
        assert imgs.size(0) >= self.n_pseudo, "need >= n_pseudo images"
        self.pseudo.data.copy_(imgs[: self.n_pseudo].clamp(0, 1)
                               + 0.02 * torch.randn_like(self.pseudo))

    def _pseudo_params(self):
        """Encode the K pseudo-inputs -> their posterior means/logvars."""
        u = self.pseudo.clamp(0, 1)
        return self.encoder(u)          # (K, D), (K, D)

    # -- prior (the only thing that changes vs baseline) -------------------- #
    def log_prior(self, z):
        # p(z) = (1/K) sum_k N(z | mu_k, var_k)
        mu_k, lv_k = self._pseudo_params()               # (K, D)
        z_e = z.unsqueeze(1)                             # (B, 1, D)
        mu_e = mu_k.unsqueeze(0)                         # (1, K, D)
        lv_e = lv_k.unsqueeze(0)                         # (1, K, D)
        log_comp = _log_normal_diag(z_e, mu_e, lv_e)     # (B, K)
        return torch.logsumexp(log_comp, dim=1) - math.log(self.n_pseudo)

    def sample_prior(self, n, device):
        # pick K components uniformly, then sample their Gaussians
        mu_k, lv_k = self._pseudo_params()
        idx = torch.randint(0, self.n_pseudo, (n,), device=device)
        mu = mu_k[idx]
        std = (0.5 * lv_k[idx]).exp()
        return mu + std * torch.randn_like(std)


def build_model(kind: str, **kw):
    kind = kind.lower()
    if kind in ("baseline", "vae", "gaussian"):
        kw.pop("n_pseudo", None)
        return VAE(**kw)
    if kind in ("vampprior", "vamp", "improved"):
        return VampVAE(**kw)
    raise ValueError(f"unknown model kind: {kind}")
