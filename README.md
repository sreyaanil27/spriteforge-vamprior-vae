# 🎮 SpriteForge — Overcoming the Prior-Hole Problem in VAEs with a VampPrior

**Generative AI — CAC project.** Pick one architecture, study it, take one of its
limitations, fix it with a structural modification, benchmark the fix, and deploy
it to a real-world use-case.

- **Architecture:** Variational Autoencoder (VAE)
- **Bottleneck:** the **prior-hole problem** — the fixed `N(0, I)` prior doesn't
  match the aggregated posterior, so sampling lands in low-density "holes" and
  decodes to muddy, between-class junk. (Deliberately *different* from the usual
  posterior-collapse / blurry-reconstruction topics.)
- **Fix:** replace the fixed prior with a **VampPrior** — a learned mixture of
  the posterior evaluated at `K` data-initialised pseudo-inputs
  (Tomczak & Welling, 2018).
- **Use-case:** **SpriteForge**, an instant game-item sprite generator for indie
  developers (Gradio demo).

---

## 🏆 Headline result

Same encoder/decoder for both models — **only the prior differs**, so the gain is
attributable to the fix alone.

| Metric | Baseline VAE | **VampPrior VAE** | Winner |
|---|---|---|---|
| **Hole rate** — % unrecognisable prior samples (↓) | 7.6 % | **0.0 %** | VampPrior |
| **Fréchet Sprite Distance** (↓) | 135.1 | **54.6** | VampPrior |
| Sample confidence (↑) | 0.941 | **1.000** | VampPrior |
| Mode coverage 0–1 (↑) | 0.987 | 0.966 | ~tie |
| Test NLL, nats/img (↓) | 506.4 | **502.1** | VampPrior |
| Final val ELBO (↑) | −480.1 | **−475.8** | VampPrior |

The VampPrior **eliminates hole samples entirely** and **halves** the Fréchet
Sprite Distance. See [`reports/`](reports/) for the full write-ups and
[`results/`](results/) for all numbers and figures.

### Baseline (left) vs VampPrior (right) — samples drawn from the prior
Baseline prior samples contain muddy "hole" blobs; VampPrior samples are clean,
usable sprites.

| Baseline VAE | VampPrior VAE |
|---|---|
| ![baseline](results/samples_baseline.png) | ![vampprior](results/samples_vampprior.png) |

### Why it happens — latent space (PCA)
The baseline collapses all six item types into one Gaussian blob (so its prior
samples are ambiguous mixtures); the VampPrior keeps six clean, separated
clusters and places its prior right on them.

![latent](results/latent_pca.png)
![holes](results/confidence_hist.png)

---

## 📦 Project structure

```
spriteforge-vamprior-vae/
├── data/
│   └── sprite_generator.py     # procedural, multimodal game-item sprites (no download)
├── src/
│   ├── dataset.py              # torch Dataset + deterministic train/val/test split
│   ├── models.py               # VAE (baseline) and VampVAE (VampPrior) — shared enc/dec
│   ├── train.py                # shared training loop (KL warm-up, cosine LR)
│   ├── classifier.py           # frozen sprite classifier for sample-quality metrics
│   ├── metrics.py              # NLL, Fréchet Sprite Distance, hole rate, MMD, (opt) FID
│   └── utils.py                # seeding, image grids, checkpoints
├── experiments/
│   └── run_all.py              # trains both models, logs metrics, writes figures
├── app/
│   └── app.py                  # Gradio demo (Phase 4) — live baseline-vs-VampPrior
├── reports/
│   ├── phase1_comparative_study.md   # Phase 1
│   └── phase2_proposal.md            # Phase 2
├── results/                    # metrics.json, results_table.md, figures, checkpoints
├── requirements.txt
└── README.md
```

Maps directly onto the four assignment phases:

| Phase | Deliverable | Where |
|---|---|---|
| 1 — Comparative study | Transformer/GAN/VAE/Diffusion across stability, quality, speed, interpretability | `reports/phase1_comparative_study.md` |
| 2 — Bottleneck + proposal | Prior-hole problem + VampPrior math | `reports/phase2_proposal.md` |
| 3 — Implementation + benchmarking | Baseline vs improved, quantitative metrics | `src/`, `experiments/run_all.py`, `results/` |
| 4 — Deployment | Gradio sprite generator | `app/app.py` |

---

## 🚀 Quickstart

```bash
# 1. install
pip install -r requirements.txt

# 2. train both models + produce all metrics and figures (CPU-friendly, ~5 min)
python experiments/run_all.py           # add --quick for a fast smoke run

# 3. launch the demo (uses the trained checkpoints in results/)
python app/app.py                       # open http://localhost:7860
```

No dataset download is required: the sprites are generated procedurally and
deterministically, so the whole project is reproducible offline on any machine.

---

## 🔬 Method in one paragraph

A standard VAE's prior is fixed at `N(0, I)`, which cannot match a multimodal
aggregated posterior `q(z) = (1/N) Σ q(z|xₙ)` — the root of the prior-hole
problem. We replace it with a **VampPrior**,
`p(z) = (1/K) Σₖ q(z | uₖ)`, a uniform mixture of the encoder's own posterior
evaluated at `K` learnable pseudo-inputs `uₖ` (initialised from real sprites).
The prior is thus *learned* and *coupled to the encoder*, so it tracks `q(z)` and
removes the holes. Only the KL term changes (computed by Monte-Carlo with a
`logsumexp`); the encoder, decoder and reconstruction loss are untouched, making
the comparison clean.

---

## 📊 Metrics (why these)

- **Fréchet Sprite Distance (FSD)** — FID's formula computed in a frozen
  sprite-classifier's feature space instead of ImageNet-Inception's.
  Self-contained (no weight download) and domain-appropriate for 32×32 pixel-art.
- **Hole rate** — fraction of prior samples the classifier cannot confidently
  recognise (max-softmax < 0.70): a direct, *decoded-space* count of holes.
- **Test NLL / ELBO** — likelihood, via an importance-weighted bound.
- **Mode coverage & sample confidence** — diversity and per-sample quality.
- **Inception-FID** — optional; auto-skipped offline (`null` in `results/`).

> *Note:* a naive latent-space MMD between `p(z)` and `q(z)` is **not** used as a
> primary metric: a vanilla VAE's KL term drives `q(z) → N(0, I)`, so the
> baseline scores a tiny MMD *by construction* even when its decoded samples are
> poor. Prior-hole quality must be judged on **decoded** images — hence FSD and
> hole rate. (The latent MMD is still logged, as a secondary diagnostic.)

---

## 📚 References

- M. Tomczak, M. Welling. *VAE with a VampPrior.* AISTATS 2018.
- D. P. Kingma, M. Welling. *Auto-Encoding Variational Bayes.* ICLR 2014.
- M. Hoffman, M. Johnson. *ELBO surgery.* 2016.
- Heusel et al. *GANs Trained by a Two Time-Scale Update Rule (FID).* NeurIPS 2017.

---

*Dataset is synthetic and generated by this repository; no third-party assets are
redistributed.*
