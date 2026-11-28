# SpriteForge — Benchmark Results

Evaluation sprite-classifier test accuracy: **1.000** (used for sample-quality metrics).

| Metric | Baseline VAE | VampPrior VAE | Winner |
|---|---|---|---|
| **Frechet Sprite Distance** (lower better) | 135.065 | 54.119 | VampPrior |
| **Hole rate** — % unrecognisable prior samples (lower better) | 0.076 | 0.0 | VampPrior |
| Sample confidence (higher better) | 0.9409 | 1.0 | VampPrior |
| Mode coverage 0-1 (higher better) | 0.9871 | 0.9662 | baseline |
| Test NLL (nats/img, lower better) | 506.38 | 502.06 | VampPrior |
| Final val ELBO (higher better) | -480.11 | -475.76 | VampPrior |
| FID (Inception, lower better) | 92.65 | 25.04 | VampPrior |
| Latent MMD gap (secondary diagnostic*) | 0.0019 | 0.006 | baseline |
| Params | 530,435 | 837,635 |  |
| Train time (s) | 332.1 | 530.0 |  |

\*Latent MMD compares prior samples to the aggregated posterior in *latent* space. Because a standard VAE's KL term pulls its posterior toward N(0, I), the baseline attains a tiny latent MMD *by construction* even when its decoded samples are poor. It is therefore reported only as a secondary diagnostic; the prior-hole effect is measured in **decoded** space by Frechet Sprite Distance and hole rate.