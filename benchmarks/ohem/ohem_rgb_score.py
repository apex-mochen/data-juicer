"""A deterministic CPU image classifier for the OHEM CLI benchmark."""

import numpy as np
from PIL import Image


def features(image):
    small = image.convert("RGB").resize((4, 4), Image.Resampling.BOX)
    return np.asarray(small, dtype=np.float64).reshape(-1) / 255


def model_factory(centroids_file):
    return np.load(centroids_file, allow_pickle=False)


def losses(model, rows, labels):
    logits = -32 * ((rows[:, None, :] - model[None, :, :]) ** 2).mean(axis=2)
    maxima = logits.max(axis=1, keepdims=True)
    log_normalizer = np.log(np.exp(logits - maxima).sum(axis=1)) + maxima[:, 0]
    return log_normalizer - logits[np.arange(len(labels)), labels]


def score_fn(model, samples, images, device):
    if any(len(row) != 1 for row in images):
        raise ValueError("Each fixture row must decode exactly one image")
    rows = np.stack([features(row[0]) for row in images])
    labels = [row["label"] for row in samples]
    return losses(model, rows, labels)
