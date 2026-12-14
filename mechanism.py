"""Two-prefix example comparing realized and history-dependent supervision weights."""
import math
import torch


def absolute(x, s):
    return s * math.sqrt(2 / math.pi) * torch.exp(-0.5 * (x / s) ** 2) + x * torch.erf(
        x / (math.sqrt(2) * s)
    )


def score(y, m, s):
    return absolute(y - m, s) - s / math.sqrt(math.pi)


def mechanism(n=400000):
    # Integrate with respect to the standard normal density for each prefix.
    t = torch.linspace(-10, 10, n + 1, dtype=torch.float64)
    pdf = torch.exp(-0.5 * t * t) / math.sqrt(2 * math.pi)
    s = math.sqrt(1.81)
    ratio = []
    for center in (0.0, 3.0):
        ref = score(t + center, 0.3, s)
        w = (ref - score(t, 0.0, 1.0)).clamp_min(0) / ref.clamp_min(1e-6)
        ratio.append(float(torch.trapz(w * pdf, t)))
    rare = 0.1 * ratio[1] / (0.9 * ratio[0] + 0.1 * ratio[1])
    for blur in (0.0, 0.15):
        spread = math.sqrt(1 + blur ** 2)
        sd = math.sqrt(1.81 + blur ** 2)

        def distance(x, y, a, b):
            return float(absolute(torch.tensor(x - y, dtype=torch.float64), math.hypot(a, b))) - (
                a + b
            ) / math.sqrt(math.pi)

        d = distance(0.0, 3.0, spread, spread)
        e1 = distance(0.3, 0.0, sd, spread) - 0.1 ** 2 * d
        e2 = distance(0.3, 3.0, sd, spread) - 0.9 ** 2 * d
        diffs = (0.9 * e1 + 0.1 * e2, (1 - rare) * e1 + rare * e2)
        print(
            "bandwidth",
            blur,
            "conditional gains",
            ratio,
            "rare weight",
            rare,
            "differences",
            diffs,
        )
        assert diffs[0] > 0 > diffs[1]
    return rare


if __name__ == "__main__":
    torch.set_num_threads(2)
    mechanism()
