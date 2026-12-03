
"""TP7 : fonctions de coût de la séance (notations du cours)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def nt_xent(z1, z2, tau: float = 0.2):
    """InfoNCE / NT-Xent."""

    n = z1.size(0)

    # Concaténation et normalisation des deux vues
    z = F.normalize(torch.cat([z1, z2]), dim=1)

    # Similarités entre toutes les représentations
    logits = z @ z.T / tau

    # Exclusion de la diagonale
    eye = torch.eye(2 * n, dtype=torch.bool, device=z.device)
    logits = logits.masked_fill(eye, float("-inf"))

    # Indices des exemples positifs
    targets = torch.cat([
        torch.arange(n, 2 * n),
        torch.arange(0, n)
    ]).to(z.device)

    return F.cross_entropy(logits, targets)


def batch_hard_triplet(emb, labels, margin: float = 0.2):
    """Triplet batch-hard."""

    z = F.normalize(emb, dim=1)
    d = (2 - 2 * z @ z.T).clamp_min(1e-12).sqrt()

    same = labels[:, None] == labels[None, :]

    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)

    d_ap = d.masked_fill(~same | eye, float("-inf")).amax(dim=1)
    d_an = d.masked_fill(same, float("inf")).amin(dim=1)

    losses = F.relu(d_ap - d_an + margin)

    return losses.mean(), (losses > 0).float().mean()


class ArcFaceHead(nn.Module):
    """ArcFace : marge additive sur l'angle."""

    def __init__(self, dim: int, n_classes: int, s: float = 30.0, m: float = 0.3):
        super().__init__()

        self.W = nn.Parameter(torch.empty(n_classes, dim))
        nn.init.xavier_uniform_(self.W)

        self.s, self.m = s, m

    def forward(self, emb, labels):

        cos = F.linear(
            F.normalize(emb, dim=1),
            F.normalize(self.W, dim=1)
        )

        theta = torch.acos(cos.clamp(-1 + 1e-7, 1 - 1e-7))

        target = F.one_hot(labels, cos.size(1)).bool()

        logits = torch.where(target, torch.cos(theta + self.m), cos)

        return F.cross_entropy(self.s * logits, labels)
