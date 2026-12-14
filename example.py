"""Reproduce the four-hour Jena forecast from the first Weather_96 test window."""
import argparse
from pathlib import Path
import torch
from series import Series, ROOT
from mpf import load_pretrained
from distribution import seed


@torch.inference_mode()
def example(folder):
    seed()
    data = Series("Weather", 96, folder)
    model = load_pretrained("Weather_96")
    origins = data.indices[2][: model.config["batch"]]
    x, y, _ = data.batch(origins)
    mu, sd, params = model(x, origins)
    cell = (0, 23, 1)
    center, unit = data.mean[1], data.std[1]
    p, m1, m2, s1, s2 = (z[cell] for z in params)
    freezing = -center / unit
    gaussian = torch.special.ndtr((freezing - mu[cell]) / sd[cell])
    prob = p * torch.special.ndtr((freezing - m1) / s1) + (1 - p) * torch.special.ndtr(
        (freezing - m2) / s2
    )
    print(f"Origin {int(origins[0])}, lead 24, air temperature")
    print(f"Mean {float(mu[cell]*unit+center):.2f} C, SD {float(sd[cell]*unit):.2f} C")
    print(f"Below freezing, Gaussian {float(gaussian):.2%}, MPF {float(prob):.2%}")
    print(f"Observed {float(y[cell]*unit+center):.2f} C")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    example(cli.parse_args().data)
