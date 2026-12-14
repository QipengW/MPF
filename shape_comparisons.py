"""Paired readout experiment. Only the original validation fold fits each network."""
import argparse
import csv
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np
import torch
from torch import nn
from distribution import components, crps_mix, features, seed, Head, SEED, STEPS, BATCH, normal_crps
from calibration import sample
from series import Series, SETTINGS, DEVICE, ROOT
from mpf import load_pretrained
from evaluate import reference, intervals

K = 19
NAMES = ('restricted', 'atoms', 'free', 'paired', 'published')
METRICS = NAMES + ('base_mse', 'free_mse', 'base_mae', 'free_mae', 'abs_shift', 'gaussian')


class Output(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        # Match the initialization of the published shape network.
        seed()
        _ = Head(False)
        self.body = Head(True).fc
        if mode in ('atoms', 'free'):
            size = K if mode == 'atoms' else 5
            last = nn.Linear(16, size)
            nn.init.zeros_(last.weight)
            initial = ([NormalDist().inv_cdf((i+.5)/K) for i in range(K)]
                       if mode == 'atoms' else [1.45, 0., .32, 0., 0.])
            last.bias.data.copy_(torch.tensor(initial))
            self.body[-1] = last
        self.register_buffer('ranks', torch.arange(1, K+1) * (2/K) - ((K+1)/K))
        self.register_buffer('mask', torch.tensor([1., 1., 0., 0., 0., 1.]))

    def forward(self, x, m, s, y):
        a = self.body(x * self.mask if self.mode == 'restricted' else x)
        if self.mode == 'atoms':
            z = a - a.mean(-1, keepdim=True)
            z = z / z.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
            z = z.sort(dim=-1).values
            e = (y - m).unsqueeze(-1) - s.unsqueeze(-1)*z
            return e.abs().mean(-1) - s*(z*self.ranks).mean(-1)
        if self.mode == 'free':
            # Extra logits free both moments. The initial distribution agrees with MPF.
            m = m + s*a[..., 3]
            s = s*a[..., 4].exp()
            a = a[..., :3]
        return crps_mix(components(m, s, a), y)


def fit(key, folder, out):
    cfg = SETTINGS[key]
    data = Series(cfg['dataset'], cfg['horizon'], folder)
    data.values[torch.as_tensor(data.visibility == 2, device=DEVICE)] = float('nan')
    data.indices[2] = data.indices[2][:0]
    frozen = load_pretrained(key)
    table = sample(frozen, data, cfg['batch'])
    assert torch.isfinite(table).all()
    heads = nn.ModuleList([Output(mode) for mode in NAMES[:-1]]).to(DEVICE)
    opt = torch.optim.Adam(heads.parameters(), lr=.003, foreach=True)
    gen = torch.Generator(device=DEVICE).manual_seed(SEED)
    for _ in range(STEPS):
        b = table[torch.randint(len(table), (BATCH,), device=DEVICE, generator=gen)]
        m, s, y = b[:, -3:].unbind(1)
        losses = [net(b[:, :6], m, s, y).mean() for net in heads]
        opt.zero_grad(set_to_none=True)
        sum(losses).backward()
        for net in heads:
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
    assert all(torch.isfinite(t).all() for t in heads.parameters())
    np.savez(out / (key+'.npz'), **{k:v.detach().cpu().numpy() for k,v in heads.state_dict().items()})
    print('fitted', key, len(table), flush=True)


@torch.inference_mode()
def score(key, folder, out):
    cfg = SETTINGS[key]
    data = Series(cfg['dataset'], cfg['horizon'], folder)
    model = load_pretrained(key)
    heads = nn.ModuleList([Output(mode) for mode in NAMES[:-1]]).to(DEVICE)
    with np.load(out / (key+'.npz'), allow_pickle=False) as state:
        heads.load_state_dict({k:torch.from_numpy(state[k]) for k in state.files})
    heads.eval()
    groups = []
    for origins in data.indices[2].split(cfg['batch']):
        x, y, mask = data.batch(origins)
        m, s = model.moments(x, origins)
        feats = features(x, m, s)
        vals = [net(feats, m, s, y) for net in heads]
        vals.append(crps_mix(components(m, s, model.head.shape(feats)), y))
        shift = s*heads[2].body(feats)[..., 3]
        err = m-y
        vals.extend([err.square(), (err+shift).square(), err.abs(), (err+shift).abs(),
                     shift.abs(), normal_crps(m, s, y)])
        sums = [(v if mask is None else v*mask).sum((1,2), dtype=torch.float64) for v in vals]
        count = mask.sum((1,2)) if mask is not None else torch.full_like(sums[0], y[0].numel())
        groups.append(torch.stack([origins, *sums, count], dim=1))
    arr = torch.cat(groups).cpu().numpy()
    assert np.isfinite(arr).all()
    np.save(out / (key+'_sums.npy'), arr)
    total = arr.sum(0)
    record = dict(setting=key, targets=int(total[-1]), **dict(zip(METRICS,total[1:-1]/total[-1])))
    ref = reference()[key]
    assert int(ref['targets']) == record['targets']
    assert abs(float(ref['mpf']) - record['published']) < 5e-5, (key, record, ref['mpf'])
    for i, name in enumerate(NAMES[:3]):
        per = arr[:,[0, i+1, 4, 4, 4]]
        ci = intervals(key, per, list(SETTINGS).index(key), data)[0]
        record[name+'_gain'] = 100*(1-record['paired']/record[name])
        record[name+'_lo'],record[name+'_hi'] = ci
    return record


def run(keys, folder_for, out):
    out.mkdir(exist_ok=True,parents=True)
    seed()
    for key in keys:
        if not (out / (key+'.npz')).is_file():
            fit(key, folder_for(key), out)
    with (out / 'shape_comparisons.csv').open('w',encoding='utf8',newline='') as f:
        for key in keys:
            row = score(key, folder_for(key), out)
            if key == keys[0]:
                writer = csv.DictWriter(f,fieldnames=row,lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data',type=Path,default=ROOT/'data')
    cli.add_argument('--out',type=Path,default=ROOT/'runs'/'shape_comparisons')
    args = cli.parse_args()
    run(list(SETTINGS), lambda _:args.data, args.out)
