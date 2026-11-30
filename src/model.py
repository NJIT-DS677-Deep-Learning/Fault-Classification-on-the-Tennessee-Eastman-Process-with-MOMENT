"""MOMENT for 21-class TEP fault classification, pretrained or from scratch."""

import json

import torch
from huggingface_hub import hf_hub_download
from momentfm import MOMENTPipeline

MODEL_ID = "AutonLab/MOMENT-1-base"
SEQ_LEN = 512  # MOMENT always takes 512 time steps per sensor


def load_config():
    """MOMENT's architecture settings, without the trained weights."""
    with open(hf_hub_download(MODEL_ID, "config.json")) as f:
        return json.load(f)


class NoWindowNorm(torch.nn.Module):
    """Stand-in that skips MOMENT's per-window normalization."""

    def forward(self, x, mask=None, mode="norm"):
        return x


def build_model(pretrained, window_norm=True, n_channels=52, num_class=21):
    """Same architecture either way. Only the starting weights differ.

    window_norm=False turns off MOMENT's per-window normalization, which removes
    each sensor's average level within a window (and with it, step changes).
    """
    settings = {
        "task_name": "classification",
        "n_channels": n_channels,
        "num_class": num_class,
        "freeze_encoder": False,
        "freeze_embedder": False,
        "freeze_head": False,
    }
    if pretrained:
        model = MOMENTPipeline.from_pretrained(MODEL_ID, model_kwargs=settings)
    else:
        model = MOMENTPipeline(load_config(), model_kwargs=settings)  # random weights
    model.init()
    if not window_norm:
        model.normalizer = NoWindowNorm()
    return model


def pad_windows(x):
    """Pad windows on the left to 512 steps and mark which steps are real.

    x: (batch, 52, window) -> x: (batch, 52, 512), mask: (batch, 512)
    """
    batch, channels, window = x.shape
    padded = torch.zeros(batch, channels, SEQ_LEN, dtype=x.dtype, device=x.device)
    padded[:, :, -window:] = x
    mask = torch.zeros(batch, SEQ_LEN, device=x.device)
    mask[:, -window:] = 1
    return padded, mask
