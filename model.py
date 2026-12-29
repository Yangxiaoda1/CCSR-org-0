import torch
from torch import nn
import torch.nn.functional as F
from common import spec


def normalized(a):
    return F.normalize(a, dim=-1)


def prepare(x, mean):
    return torch.cat([normalized(a) for a in (x - mean).split([1024, 768], -1)], -1)


class Model(nn.Module):
    def __init__(self, tag, v):
        super().__init__()
        c, s, space, prep, g, n = tag.split("_")
        self.orthogonal = space.endswith("block")
        self.act = space.removesuffix("block").removesuffix("shared")
        self.gamma = int(g)
        self.dim = 2048 if self.orthogonal else 1024
        self.down = nn.Linear(768, 128)
        self.encoder = nn.TransformerEncoderLayer(
            128, 4, 256, 0.0, batch_first=True, activation="gelu"
        )
        self.out = nn.Linear(128, 3)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

        def project(d, k):
            if k == "lin":
                return nn.Linear(d, 1024, bias=False)
            return nn.Sequential(
                nn.LayerNorm(d),
                nn.Linear(d, int(k)),
                nn.GELU(),
                nn.Linear(int(k), 1024, bias=False),
            )

        self.pc = project(1024, c)
        self.ps = project(768, s)
        self.prompt = nn.Parameter(torch.zeros(2, self.dim), requires_grad=v != "wo_PR")
        self.register_buffer("joint", torch.zeros(1, self.dim))

    def logits(self, t, m):
        z = self.encoder(self.down(t), src_key_padding_mask=~m.bool())
        h = self.out((z * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True))
        return h

    def gate(self, t, m):
        return self.logits(t, m).softmax(-1)

    def encode(self, x):
        a, b = x.split([1024, 768], -1)
        c = normalized(a + self.pc(a))
        style = self.ps(F.dropout(b, spec["style_dropout"], self.training))
        if spec["style_scale"] is not None:
            style = spec["style_scale"] * normalized(style)
        s = normalized(F.pad(b, (0, 256)) + style)
        if self.act:

            def output(y):
                if self.act == "relu":
                    return normalized(F.relu(y))
                if self.act.startswith("soft"):
                    return normalized(F.softplus(y * int(self.act[4:] or "32")))
                if self.act == "sig":
                    return normalized((y * 32).sigmoid())
                raise ValueError(self.act)

            c, s = output(c), output(s)
        if self.orthogonal:
            c = F.pad(c, (0, 1024))
            s = F.pad(s, (1024, 0))
        return c, s

    def prompt_for(self, k):
        return torch.cat([self.prompt, self.joint]).index_select(0, k)

    def train_embedding(self, x, w):
        c, s = self.encode(x)
        f = w[:, :1] * c + w[:, 1:2] * s
        return normalized(f + self.prompt_for(w.argmax(1)))

    def infer(self, x, routes):
        c, s = self.encode(x)
        for w in routes:
            i = int(w.argmax())
            f = [c, s, w[0] * c + w[1] * s][i]
            yield normalized(f + self.prompt_for(w.argmax().view(1)))


def paper_loss(sims, y, pos, diag, other):
    # Eq. 7 literally excludes column j, not anchor i. Eq. 8 includes the diagonal.
    # Each anchor has exactly two matching indices, i and its paired example.
    a = sims / spec["tau"]
    self_term = torch.logsumexp(a.masked_fill(diag, -torch.inf), 1) - a.diagonal()
    pair_term = torch.logsumexp(a.masked_fill(other, -torch.inf), 1) - a[y, pos]
    return (self_term + pair_term).sum()
