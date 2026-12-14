"""Small, checkpoint-compatible implementations of the two channel mixers.
Only the configurations used in the selected experiments are implemented here.
See the README for the original EMAformer and SOFTS publications.
"""
import torch
from torch import nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """Attend to variables at a shared forecast origin with four heads."""

    def __init__(self):
        super().__init__()
        for op in ("query", "key", "value", "out"):
            setattr(self, op + "_projection", nn.Linear(128, 128))

    def forward(self, x):
        b, n, _ = x.shape
        q, k, v = [
            proj(x).reshape(b, n, 4, 32)
            for proj in (self.query_projection, self.key_projection, self.value_projection)
        ]
        logits = torch.einsum("blhe,bshe->bhls", q, k) * (32 ** -0.5)
        prob = F.dropout(logits.softmax(-1), p=0.1, training=self.training)
        mixed = torch.einsum("bhls,bshd->blhd", prob, v)
        return self.out_projection(mixed.reshape(b, n, -1))


class StarPool(nn.Module):
    """Channel pooling in SOFTS. At inference we integrate out the sampled channel."""

    def __init__(self):
        super().__init__()
        self.gen1 = nn.Linear(64, 64)
        self.gen2 = nn.Linear(64, 16)
        self.gen3 = nn.Linear(80, 64)
        self.gen4 = nn.Linear(64, 64)

    def forward(self, x):
        b, n, _ = x.shape
        values = self.gen2(F.gelu(self.gen1(x)))
        prob = values.softmax(dim=1)
        if self.training:
            ids = torch.multinomial(prob.transpose(1, 2).reshape(b * 16, n), 1)
            pool = values.gather(1, ids.view(b, 1, 16))
        else:
            pool = (values * prob).sum(1, keepdim=True)
        return self.gen4(F.gelu(self.gen3(torch.cat((x, pool.expand(-1, n, -1)), dim=-1))))


class MixingBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attention = StarPool() if dim == 64 else ChannelAttention()
        self.conv1 = nn.Conv1d(dim, 2 * dim, 1)
        self.conv2 = nn.Conv1d(2 * dim, dim, 1)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(0.1)

    def forward(self, x):
        skip = self.norm1(x + self.drop(self.attention(x)))
        hidden = self.drop(F.gelu(self.conv1(skip.transpose(1, 2))))
        return self.norm2(skip + self.drop(self.conv2(hidden).transpose(1, 2)))


class Tokens(nn.Module):
    def __init__(self, mode, data):
        super().__init__()
        is_ema = mode == "EMAformer"
        if mode not in {"SOFTS", "EMAformer"}:
            raise ValueError(mode)
        self.dim = d = 128 if is_ema else 64
        self.enc_embedding = nn.Module()
        self.enc_embedding.value_embedding = nn.Linear(96, d)
        self.drop = nn.Dropout(0.1)
        self.encoder = nn.Module()
        self.encoder.attn_layers = nn.ModuleList(MixingBlock(d) for _ in range(1 if is_ema else 2))
        if is_ema:
            self.encoder.norm = nn.LayerNorm(d)
            self.projector = nn.Sequential(
                nn.Linear(d, 256),
                nn.GELU(),
                nn.Identity(),
                nn.Linear(256, 512),
                nn.GELU(),
                nn.Identity(),
                nn.Linear(512, data.horizon),
            )
            self.channel_embedding = nn.Parameter(torch.zeros(data.channels, d))
            self.phase_embedding = nn.Embedding(data.period, d)
            nn.init.xavier_normal_(self.phase_embedding.weight)
            self.joint_embedding = nn.Embedding(data.period, data.channels * d)
            nn.init.xavier_normal_(self.joint_embedding.weight)
            nn.init.xavier_normal_(self.channel_embedding)
        else:
            self.projection = nn.Linear(d, data.horizon)

    def forward(self, history, phase):
        center = history.mean(1, keepdim=True).detach()
        centered = history - center
        sd = (centered.var(1, unbiased=False, keepdim=True) + 1e-5).sqrt()
        x = self.drop(self.enc_embedding.value_embedding((centered / sd).transpose(1, 2)))
        if self.dim == 128:
            clock = self.phase_embedding(phase)[:, None, :]
            joint = self.joint_embedding(phase).view_as(x)
            x = x + self.channel_embedding + clock + joint
        start = x
        for block in self.encoder.attn_layers:
            x = block(x)
        if self.dim == 128:
            y = self.projector(start + self.encoder.norm(x))
        else:
            y = self.projection(x)
        return y.transpose(1, 2) * sd + center


class Multivariate(nn.Module):
    def __init__(self, mode, data):
        super().__init__()
        self.core = Tokens(mode, data)
        self.period = data.period

    def forward(self, x, origin):
        return self.core(x, origin % self.period)
