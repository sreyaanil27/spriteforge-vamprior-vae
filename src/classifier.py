"""
A small sprite-type classifier used purely for *evaluation* of generated
samples.  It is trained once on real sprites and then frozen.

Rationale: FID with an ImageNet Inception network is a poor fit for 32x32
pixel-art and requires a large download.  A domain classifier gives two
interpretable, self-contained sample-quality signals that directly expose the
prior-hole problem:

  * confidence   = mean max-softmax over generated samples.
                   Between-mode "hole" samples look like nothing in particular
                   -> low confidence.  Clean on-manifold samples -> high.
  * coverage     = entropy of the predicted-class histogram (normalised to
                   [0, 1]).  If the generator only emits a few item types,
                   coverage collapses; full mode coverage -> ~1.0.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpriteClassifier(nn.Module):
    def __init__(self, ch=3, n_classes=6, img=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, 32, 3, 2, 1), nn.ReLU(),   # 16
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),   # 8
            nn.Conv2d(64, 64, 3, 2, 1), nn.ReLU(),   # 4
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.net(x)

    def features(self, x):
        """64-d penultimate features (before the final Linear) — used for a
        domain-specific Frechet distance (an Inception-free FID)."""
        for layer in list(self.net)[:-1]:
            x = layer(x)
        return x


def train_classifier(train_loader, device, n_classes=6, epochs=6, lr=1e-3):
    clf = SpriteClassifier(n_classes=n_classes).to(device)
    opt = torch.optim.Adam(clf.parameters(), lr=lr)
    clf.train()
    for _ in range(epochs):
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(clf(x), y)
            loss.backward()
            opt.step()
    clf.eval()
    return clf


@torch.no_grad()
def classifier_accuracy(clf, loader, device):
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (clf(x).argmax(1) == y).sum().item()
        total += len(y)
    return correct / max(1, total)


@torch.no_grad()
def hole_rate(clf, samples, thresh=0.70):
    """Fraction of prior samples the classifier CANNOT confidently recognise
    (max-softmax < thresh) -> a direct, decoded-space count of 'hole' samples
    that fell between the data modes. Lower is better. Unlike a latent-space
    distance, this cannot be gamed by a posterior that merely collapses to the
    prior, because it is measured on the decoded images."""
    conf = clf(samples).softmax(1).max(1).values
    return (conf < thresh).float().mean().item()


@torch.no_grad()
def confidences(clf, samples):
    """Per-sample max-softmax (for plotting the confidence histogram)."""
    return clf(samples).softmax(1).max(1).values.cpu().numpy()


@torch.no_grad()
def sample_quality(clf, samples, n_classes=6):
    """samples: (N, 3, H, W) in [0, 1]. Returns (confidence, coverage)."""
    logits = clf(samples)
    probs = logits.softmax(1)
    confidence = probs.max(1).values.mean().item()
    preds = probs.argmax(1)
    hist = torch.bincount(preds, minlength=n_classes).float()
    p = hist / hist.sum().clamp(min=1)
    ent = -(p * (p + 1e-12).log()).sum().item()
    coverage = ent / torch.log(torch.tensor(float(n_classes))).item()
    return confidence, coverage
