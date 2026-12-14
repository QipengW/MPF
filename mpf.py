"""Load a trained MPF and predict from a batch of standardized historical windows."""
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import torch
from torch import nn
from series import ROOT, SETTINGS, DEVICE, sha, amp
from backbones import build
from distribution import Readout, Controls, components, features


class MPF(nn.Module):
    def __init__(self, data, config):
        super().__init__()
        self.config = config
        self.parent = build(data, config)
        # Calibration modules are fitted later and should not alter the dropout sequence.
        devices = [torch.cuda.current_device()] if DEVICE == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            self.head = Readout().to(DEVICE)
            self.control = Controls().to(DEVICE)
        self.mixed = config["mixed_bf16"]

    def moments(self, x, origin):
        if x.ndim != 3 or x.shape[1:] != (96, self.config["features"]):
            raise ValueError(
                "Expected a batch of 96-step windows with the configured channel count"
            )
        if origin.dtype != torch.long or origin.shape != (x.size(0),):
            raise ValueError("Supply a vector of integer indices, one per forecast")
        with amp(self.mixed):
            mu, sd = self.parent(x, origin)[:2]
        return mu.float(), sd.float()

    def forward(self, x, origin):
        """Return predicted mean, standard deviation and (p, m1, m2, u1, u2)."""
        mu, sd = self.moments(x, origin)
        shape = self.head.shape(features(x, mu, sd))
        return mu, sd, components(mu, sd, shape)


def save_weights(model, path):
    arrays = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    np.savez_compressed(path, **arrays)


def load_pretrained(setting, weights=None):
    """Rebuild layout from metadata. All fitted buffers come from the weight file."""
    cfg = SETTINGS[setting]
    path = Path(weights) if weights is not None else ROOT / "weights" / (setting + ".npz")
    if weights is None and sha(path) != cfg["weights_sha256"]:
        raise ValueError(f"Checksum mismatch for {setting}")
    n, c = sum(cfg["fold_lengths"]), cfg["features"]
    h = cfg["horizon"]
    # The storage for training-time climatology is reconstructed from the state dict.
    data = SimpleNamespace(
        horizon=h,
        name=cfg["dataset"],
        channels=c,
        period=cfg["period"],
        values=torch.zeros(1, c, device=DEVICE).expand(n, c),
        valid=None,
        visibility=np.repeat(np.arange(3), cfg["fold_lengths"]),
        fold_lengths=cfg["fold_lengths"],
        past=torch.arange(-96, 0, device=DEVICE),
        future=torch.arange(h, device=DEVICE),
    )
    model = MPF(data, cfg)
    with np.load(path, allow_pickle=False) as z:
        weights = {k: torch.from_numpy(z[k]) for k in z.files}
    model.load_state_dict(weights, strict=True)
    return model.eval().requires_grad_(False)
