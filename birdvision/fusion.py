"""Fusion heads, explicit missing-modality masks, and validation-only calibration."""

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, rel_entr, softmax
from torch import nn
from torch.nn import functional as F

from .align import Projection, infonce
from .baseline import metrics

ARCHITECTURES = ("concat", "weighted", "cross_attention")
MODES = {"both": (True, True), "image_only": (True, False), "audio_only": (False, True)}


class FusionNet(nn.Module):
    def __init__(self, image_dim, audio_dim, dim, classes, architecture):
        super().__init__()
        if architecture not in ARCHITECTURES or dim < 1:
            raise ValueError(f"Invalid fusion architecture or shared dimension: {architecture}, {dim}")
        self.projection = Projection(image_dim, audio_dim, dim)
        self.architecture = architecture
        self.dim = dim
        if architecture == "weighted":
            self.gate = nn.Sequential(nn.Linear(2 * dim + 2, dim), nn.GELU(), nn.Linear(dim, 2))
            width = dim + 2
        else:
            width = 2 * dim + 2
        if architecture == "cross_attention":
            if dim % 16:
                raise ValueError("Cross-attention needs a dimension divisible by 16")
            self.image_tokens = nn.Linear(dim, dim)
            self.audio_tokens = nn.Linear(dim, dim)
            self.image_attends = nn.MultiheadAttention(dim // 4, 4, batch_first=True)
            self.audio_attends = nn.MultiheadAttention(dim // 4, 4, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Linear(width, 2 * dim), nn.LayerNorm(2 * dim), nn.GELU(),
            nn.Dropout(0.1), nn.Linear(2 * dim, classes),
        )

    def forward(self, image, audio, available):
        zi, za = self.project(image, audio)
        return self.fuse(zi, za, available)

    def project(self, image, audio):
        return self.projection(F.normalize(image, dim=-1), F.normalize(audio, dim=-1))

    def fuse(self, zi, za, available):
        if (available.shape != (len(zi), 2) or len(za) != len(zi)
                or available.dtype != torch.bool or not available.any(dim=1).all()):
            raise ValueError("Need a boolean [batch, 2] mask with at least one modality per row")
        zi = torch.where(available[:, :1], zi, 0.0)
        za = torch.where(available[:, 1:], za, 0.0)
        flags = available.to(zi.dtype)
        if self.architecture == "weighted":
            logits = self.gate(torch.cat((zi, za, flags), dim=1))
            weights = logits.masked_fill(~available, float("-inf")).softmax(dim=1)
            fused = zi * weights[:, :1] + za * weights[:, 1:]
        elif self.architecture == "cross_attention":
            # Four learned tokens per modality: with only one key per direction,
            # attention weights would always be 1. Apply the residual only when
            # both streams are actually present.
            ti = self.image_tokens(zi).reshape(-1, 4, self.dim // 4)
            ta = self.audio_tokens(za).reshape(-1, 4, self.dim // 4)
            i_context = self.image_attends(ti, ta, ta, need_weights=False)[0].flatten(1)
            a_context = self.audio_attends(ta, ti, ti, need_weights=False)[0].flatten(1)
            both = available.all(dim=1, keepdim=True)
            fused = torch.cat((zi + torch.where(both, i_context, 0.0),
                               za + torch.where(both, a_context, 0.0)), dim=1)
        else:
            fused = torch.cat((zi, za), dim=1)
        return self.classifier(torch.cat((fused, flags), dim=1))


def mode_mask(count, mode, device=None):
    return torch.tensor(MODES[mode], device=device, dtype=torch.bool).expand(count, -1)


def dropout_mask(count, probability, generator):
    draws = generator.random(count)
    return torch.from_numpy(np.column_stack((
        draws >= probability / 2,
        (draws < probability / 2) | (draws >= probability),
    )))


def scores_for_modes(model, image, audio):
    model.eval()
    with torch.inference_mode():
        return {mode: model(image, audio, mode_mask(len(image), mode, image.device)).cpu().numpy()
                for mode in MODES}


def validation_scores(model, image, audio, y, available=None):
    """Use all eligible validation rows for each input mode."""
    if available is None:
        return {mode: (logits, y.cpu().numpy())
                for mode, logits in scores_for_modes(model, image, audio).items()}
    model.eval()
    scores = {}
    with torch.inference_mode():
        for mode in MODES:
            requested = mode_mask(len(image), mode, image.device)
            eligible = (~requested | available).all(dim=1)
            if not eligible.any():
                raise ValueError(f"No eligible validation samples for {mode}")
            logits = model(image[eligible], audio[eligible], requested[eligible]).cpu().numpy()
            scores[mode] = (logits, y[eligible].cpu().numpy())
    return scores


def usable_dropout_mask(requested, available):
    if available is None:
        return requested
    selected = requested & available
    # Never manufacture an input or erase the only observed modality.
    return torch.where(selected.any(dim=1, keepdim=True), selected, available)


def modality_divergence(scores, temperatures):
    """Jensen-Shannon divergence between separately calibrated single-input predictions."""
    image = softmax(scores["image_only"] / temperatures["image_only"], axis=1)
    audio = softmax(scores["audio_only"] / temperatures["audio_only"], axis=1)
    middle = (image + audio) / 2
    divergence = (rel_entr(image, middle).sum(1) + rel_entr(audio, middle).sum(1)) / 2
    return np.clip(divergence, 0.0, np.log(2.0))


def calibration(logits, y, bins=15):
    probabilities = softmax(logits, axis=1)
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == y
    error = 0.0
    for idx in range(bins):
        lo, hi = idx / bins, (idx + 1) / bins
        members = (confidence > lo) & (confidence <= hi)
        if members.any():
            error += float(members.mean() * abs(correct[members].mean()
                                               - confidence[members].mean()))
    return {"nll": float((logsumexp(logits, axis=1)
                          - logits[np.arange(len(y)), y]).mean()), "ece15": error}


def fit_temperature(logits, y):
    def nll(log_temperature):
        scaled = logits.astype(np.float64) / np.exp(log_temperature)
        return (logsumexp(scaled, axis=1) - scaled[np.arange(len(y)), y]).mean()

    result = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20)), method="bounded")
    if not result.success or not np.isfinite(result.x):
        raise ValueError("Temperature fitting failed")
    return float(np.exp(result.x))


def paired_infonce(zi, za, y, observed, temperature):
    """Use real pairs before modality dropout; never treat zero buffers as audio."""
    if observed is not None:
        keep = observed.all(dim=1)
        zi, za, y = zi[keep], za[keep], y[keep]
    if y.unique().numel() < 2:
        return zi.new_zeros(())
    return infonce(zi, za, y, temperature)


def train_fusion(image, audio, y, train, val, species, architecture, dim,
                 projection_weights, seed, epochs, batch_size, modality_dropout, *, available=None,
                 contrastive_weight=0., contrastive_temperature=0.15, history=None):
    if epochs < 1 or batch_size < 1 or not 0 <= modality_dropout < 1:
        raise ValueError("Invalid epochs, batch size, or modality dropout")
    if (not np.isfinite(contrastive_weight) or contrastive_weight < 0
            or not np.isfinite(contrastive_temperature) or contrastive_temperature <= 0):
        raise ValueError("Invalid contrastive weight or temperature")
    torch.manual_seed(seed)
    shuffle_rng = np.random.default_rng(seed)
    dropout_rng = np.random.default_rng(seed + 1)
    model = FusionNet(image.shape[1], audio.shape[1], dim, len(species), architecture)
    if projection_weights is not None:
        model.projection.load_state_dict(projection_weights, strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.02)
    val_available = available[val] if available is not None else None
    best = (-1.0, -1.0)
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        ids = shuffle_rng.permutation(train)
        for start in range(0, len(ids), batch_size):
            batch = ids[start:start + batch_size]
            requested = dropout_mask(len(batch), modality_dropout, dropout_rng)
            observed = available[batch] if available is not None else None
            mask = usable_dropout_mask(requested, observed)
            zi, za = model.project(image[batch], audio[batch])
            ce = F.cross_entropy(model.fuse(zi, za, mask), y[batch])
            aux = (paired_infonce(zi, za, y[batch], observed, contrastive_temperature)
                   if contrastive_weight else ce.new_zeros(()))
            loss = ce + contrastive_weight * aux
            if history is not None:
                losses.append([ce.item(), aux.item(), loss.item()])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scores = validation_scores(model, image[val], audio[val], y[val], val_available)
        val_metrics = {mode: metrics(target, logits, species)
                       for mode, (logits, target) in scores.items()}
        f1 = {mode: m["macro_f1"] for mode, m in val_metrics.items()}
        score = (2 * f1["both"] + f1["image_only"] + f1["audio_only"]) / 4
        if history is not None:
            history.append({"epoch": epoch, "score": score, "val_macro_f1": f1,
                            **dict(zip(("ce", "infonce", "total"), np.mean(losses, axis=0).tolist()))})
        key = (score, f1["both"])
        if key > best:
            best = key
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            info = {"epoch": epoch, "score": score, "metrics": val_metrics}
    model.load_state_dict(state)
    return model.eval(), info
