"""
SpriteForge — Gradio demo (Phase 4: Real-World Deployment).

A practical game-asset generator for indie developers: sample fresh item
sprites (gems, potions, coins, keys, shields, hearts) straight from a trained
VAE's prior.  The app loads BOTH the baseline and the VampPrior checkpoints so a
user can see, live, why fixing the prior hole matters — the baseline emits muddy
"hole" sprites, the VampPrior emits clean usable assets.

Run:
    python app/app.py
Then open the printed local URL.  Train the checkpoints first with:
    python experiments/run_all.py
"""

from __future__ import annotations
import os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "src"))

from models import build_model                     # noqa: E402
from utils import to_grid                           # noqa: E402

RESULTS = os.path.join(HERE, "results")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LATENT, N_PSEUDO = 32, 100


def _load(kind):
    path = os.path.join(RESULTS, f"ckpt_{kind}.pt")
    if not os.path.exists(path):
        return None
    ck = torch.load(path, map_location=DEVICE)
    m = build_model(kind, latent_dim=LATENT, n_pseudo=N_PSEUDO)
    m.load_state_dict(ck["state_dict"])
    m.to(DEVICE).eval()
    return m


MODELS = {"VampPrior (improved)": _load("vampprior"),
          "Baseline VAE": _load("baseline")}


@torch.no_grad()
def sample(model_name, n, seed, temperature):
    m = MODELS.get(model_name)
    if m is None:
        # blank placeholder if checkpoint missing
        return np.ones((64, 64, 3), dtype=np.float32)
    torch.manual_seed(int(seed))
    z = m.sample_prior(int(n), DEVICE) * float(temperature)
    imgs = m.decoder(z).sigmoid()
    nrow = int(np.ceil(np.sqrt(int(n))))
    return np.clip(to_grid(imgs, nrow=nrow), 0, 1)


@torch.no_grad()
def compare(n, seed):
    out = {}
    for name in ["Baseline VAE", "VampPrior (improved)"]:
        out[name] = sample(name, n, seed, 1.0)
    return out["Baseline VAE"], out["VampPrior (improved)"]


def build_ui():
    import gradio as gr
    avail = [k for k, v in MODELS.items() if v is not None]
    default = "VampPrior (improved)" if "VampPrior (improved)" in avail else (avail[0] if avail else "")

    with gr.Blocks(title="SpriteForge") as demo:
        gr.Markdown(
            "# 🎮 SpriteForge — VampPrior Sprite Generator\n"
            "Generate fresh game-item sprites by sampling a VAE's prior. "
            "The **VampPrior** model fixes the *prior-hole problem* that makes a "
            "standard VAE emit muddy, unusable sprites."
        )
        if not avail:
            gr.Markdown("⚠️ **No checkpoints found.** Run "
                        "`python experiments/run_all.py` first.")
        with gr.Tab("Generate"):
            with gr.Row():
                with gr.Column(scale=1):
                    model_dd = gr.Dropdown(avail, value=default, label="Model")
                    n_sl = gr.Slider(1, 64, value=36, step=1, label="How many sprites")
                    seed_sl = gr.Slider(0, 9999, value=42, step=1, label="Seed")
                    temp_sl = gr.Slider(0.5, 1.5, value=1.0, step=0.05,
                                        label="Temperature (variety)")
                    btn = gr.Button("Generate ✨", variant="primary")
                with gr.Column(scale=2):
                    out_img = gr.Image(label="Generated sprite sheet", height=420)
            btn.click(sample, [model_dd, n_sl, seed_sl, temp_sl], out_img)
            demo.load(sample, [model_dd, n_sl, seed_sl, temp_sl], out_img)
        with gr.Tab("Baseline vs VampPrior"):
            gr.Markdown("Same seed, same count — see the prior-hole fix directly.")
            with gr.Row():
                n2 = gr.Slider(1, 64, value=36, step=1, label="How many")
                seed2 = gr.Slider(0, 9999, value=42, step=1, label="Seed")
                cbtn = gr.Button("Compare", variant="primary")
            with gr.Row():
                base_img = gr.Image(label="Baseline VAE (holes → muddy sprites)", height=360)
                vamp_img = gr.Image(label="VampPrior (clean sprites)", height=360)
            cbtn.click(compare, [n2, seed2], [base_img, vamp_img])
    return demo


if __name__ == "__main__":
    ui = build_ui()
    ui.launch(server_name="127.0.0.1", server_port=7860, share=False)
