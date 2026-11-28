# Phase 1 — Comparative Study of Generative Architectures

**Project:** SpriteForge — Overcoming the Prior-Hole Problem in VAEs with a VampPrior
**Course:** Generative AI — CAC
**Scope:** Transformer, GAN, VAE, and Diffusion models compared across *training
stability*, *output quality*, *generation speed*, and *latent-space
interpretability*, followed by the rationale for the architecture this project
builds on.

---

## 1. The four architectures at a glance

| Architecture | Core idea | What it models |
|---|---|---|
| **Transformer** | Self-attention over a sequence of tokens; learns `p(x_t \| x_<t)` (autoregressive) or bidirectional representations. | Sequential/token data: text, code, symbolic music. |
| **GAN** | A generator and a discriminator play a minimax game; the generator learns to fool the discriminator. | Implicit density — great images, no explicit likelihood. |
| **VAE** | An encoder maps data to a latent distribution, a decoder reconstructs it; trained by maximising the Evidence Lower Bound (ELBO). | Explicit latent-variable model with a tractable likelihood bound. |
| **Diffusion** | Learns to reverse a gradual noising process; generates by denoising from pure noise over many steps. | Explicit (score-based) model; state-of-the-art image fidelity. |

---

## 2. Comparison across the four required dimensions

### 2.1 Training stability

- **Transformer** — Stable and very well understood. The main practical issues
  are sensitivity to learning-rate warm-up and large memory/compute, not
  divergence. Converges monotonically with the right schedule.
- **GAN** — The *least* stable. The adversarial minimax objective is prone to
  oscillation, vanishing discriminator gradients, and **mode collapse** (the
  generator emits a few outputs that reliably fool the discriminator). Needs
  tricks: spectral normalisation, gradient penalty, two-time-scale updates.
- **VAE** — Very stable: a single differentiable objective (ELBO) minimised by
  standard SGD. Its characteristic failure is not divergence but
  **posterior collapse** (latent dimensions ignored) and the
  **prior-hole / aggregated-posterior mismatch** this project targets.
- **Diffusion** — Stable to train (a simple denoising-regression loss, no
  adversary), though it needs many steps and careful noise scheduling.

**Ranking (most → least stable):** Transformer ≈ Diffusion > VAE > GAN.

### 2.2 Output quality

- **Diffusion** — Highest image fidelity and diversity today.
- **GAN** — Very sharp images; historically the sharpness leader, but diversity
  can suffer under mode collapse.
- **Transformer** — State-of-the-art for discrete/sequential data (text, code);
  for images requires tokenisation (e.g. VQ-GAN tokens).
- **VAE** — Historically the **blurriest** of the four, because a factorised
  Gaussian/Bernoulli likelihood averages over plausible reconstructions. Also
  limited by the prior-hole problem when *sampling* (vs reconstructing).

**Ranking (sharpest → blurriest, images):** Diffusion ≈ GAN > Transformer (tokenised) > VAE.

### 2.3 Generation speed (inference)

- **VAE** — **Fastest.** One encoder/decoder forward pass per sample.
- **GAN** — Also single-pass through the generator; very fast.
- **Transformer** — Autoregressive decoding is **sequential** (one token at a
  time) → slow for long outputs; the KV-cache helps but latency grows with
  length.
- **Diffusion** — **Slowest**: tens to thousands of sequential denoising steps
  per sample (DDIM and distillation reduce but do not eliminate this).

**Ranking (fastest → slowest):** VAE ≈ GAN > Transformer > Diffusion.

### 2.4 Latent-space interpretability

- **VAE** — **Most interpretable.** An explicit, continuous, smooth latent space
  that supports interpolation, attribute arithmetic, and disentanglement
  (β-VAE). This is a *defining strength* of the VAE.
- **Diffusion** — The latent is a noise trajectory; semantic latent directions
  exist but are less direct than a VAE's.
- **GAN** — A latent space exists and is editable (e.g. StyleGAN), but it is not
  learned by inference — there is no encoder by default.
- **Transformer** — Representations are contextual token embeddings; powerful but
  not a single structured generative latent space.

**Ranking (most → least interpretable latent):** VAE > GAN (StyleGAN) ≈ Diffusion > Transformer.

### 2.5 Summary scorecard

| Dimension | Transformer | GAN | VAE | Diffusion |
|---|---|---|---|---|
| Training stability | ★★★★★ | ★★ | ★★★★ | ★★★★ |
| Output quality (images) | ★★★ | ★★★★ | ★★ | ★★★★★ |
| Generation speed | ★★★ | ★★★★★ | ★★★★★ | ★★ |
| Latent interpretability | ★★ | ★★★ | ★★★★★ | ★★★ |

---

## 3. Why this project builds on the VAE

The assignment asks us to pick **one** architecture, pick **one** of its
disadvantages, and overcome it. We choose the **VAE** because:

1. Its strengths — **fast single-pass generation** and the **most interpretable
   latent space** — are exactly what a practical, interactive *asset generator*
   needs (instant sampling, controllable latents).
2. Its weaknesses are well-defined and *fixable with a clean structural change*,
   which suits the four-phase format.

Among the VAE's weaknesses, the most-studied ones in the class cohort are
*posterior collapse* and *blurry reconstructions*. We deliberately target a
**different, less-common** limitation:

> **The prior-hole problem** (aggregated-posterior / prior mismatch): the fixed
> `N(0, I)` prior does not match where the encoder actually places data in latent
> space. When we *sample from the prior to generate new content*, we land in
> low-density "holes" between the data modes, and the decoder turns these into
> muddy, between-class artifacts.

This is distinct from posterior collapse (dimensions going unused) and from
reconstruction blur (a likelihood issue on *seen* inputs). It specifically
degrades **generation**, which is the whole point of a generative asset tool —
making it the right bottleneck for a deployment-focused project.

The proposed fix (Phase 2) replaces the fixed prior with a **VampPrior**
(Variational Mixture of Posteriors), a learned, data-coupled prior that tracks
the aggregated posterior and removes the holes. Phases 3–4 implement, benchmark,
and deploy it as a game-sprite generator.

---

## 4. References

- Kingma & Welling (2014), *Auto-Encoding Variational Bayes.*
- Tomczak & Welling (2018), *VAE with a VampPrior*, AISTATS.
- Goodfellow et al. (2014), *Generative Adversarial Nets.*
- Ho et al. (2020), *Denoising Diffusion Probabilistic Models.*
- Vaswani et al. (2017), *Attention Is All You Need.*
- Hoffman & Johnson (2016), *ELBO surgery: another look at the ELBO* (aggregated
  posterior analysis).
