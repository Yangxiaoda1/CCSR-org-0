import sys
from pathlib import Path
import torch
from torch.nn.functional import normalize
import numpy as np
from common import check_run, seeds, variants, tag, spec
from model import Model, prepare


def cosine(z):
    return z[6480:] @ z[:6480].T


def centered(z):
    return normalize(z - z[:6480].mean(0, keepdim=True), dim=1)


def blend(a, b, t):
    return (1 - t) * a + t * b


def style_prior(a):
    return cosine((a * 3).softmax(1)).clamp_min(1e-18).log() / 3


@torch.inference_mode()
def discriminant(core, device):
    refs = torch.from_numpy(np.load(core / "train_refs.npy"))
    y = torch.nn.functional.one_hot(
        (torch.arange(12960) % 27 * 3 + refs).to(device), 81
    ).float()
    layers = []
    for k in range(3):
        x = torch.from_numpy(np.load(core / f"patch{k}.npy")).to(device)
        assert x.shape == (32400, 3200)
        a, b = x[:12960], x[12960:]
        mean = a.mean(0, keepdim=True)
        a = normalize(a - mean, dim=1)
        b = normalize(b - mean, dim=1)
        means = (y.T @ a) / y.sum(0)[:, None]
        residual = a - y @ means
        cov = residual.T @ residual
        cov.diagonal().add_(2.0)
        coef = torch.linalg.solve(cov, means.T)
        out = b @ coef - (means * coef.T).sum(1)[None, :] / 2
        layers.append((out / (a @ coef).std(0).mean()).cpu())
    return torch.stack(layers)


def dataset(core, j, device, fitted):
    gallery = "main_gallery" if j == 0 else "gallery"
    x = torch.cat(
        [
            torch.from_numpy(np.load(core / f"{key}.npy"))
            for key in [gallery, f"query{j}"]
        ]
    )
    start = 6480 * int(j > 0)
    query = 12960 + 2160 * j
    r = torch.cat(
        (fitted[:, start : start + 6480], fitted[:, query : query + 2160]), dim=1
    )
    s = r.reshape(3, 8640, 27, 3).amax(-1)
    x = prepare(x.to(device), torch.zeros(1792, device=device))
    s = s.to(device)
    views = (
        cosine(centered(x[:, :1024])),
        cosine(centered(x[:, 1024:])),
        {"4": style_prior(s[[2]].mean(0)), "mean": style_prior(s.mean(0))},
    )
    r = r.to(device)
    for k, a in [("ref", r.mean(0)), ("early", r[1]), ("deep", r[2])]:
        ids = a.argmax(1)
        views[2][k + "support"] = torch.bincount(ids[:6480], minlength=81)[
            ids[6480:]
        ].float()[:, None]
        views[2][k + "3"] = cosine((3 * a).softmax(1))
    views[2]["ibraw"] = cosine(x[:, :1024])
    views[2]["ivraw"] = cosine(x[:, 1024:])
    return x, views


def rerank(sim, initial, gram, scale, early, late):
    out = [initial.argmax(1, keepdim=True)]
    vals, idx = sim.topk(128, dim=1)
    overlap = torch.full_like(vals, -torch.inf)
    for i in range(1, 10):
        vals.masked_fill_(idx == out[-1], -torch.inf)
        overlap = torch.maximum(overlap, gram[out[-1], idx])
        penalty = scale * (early if i < 3 else 1 if i < 5 else late)
        out.append(idx.gather(1, (vals - penalty * overlap).argmax(1, keepdim=True)))
    return torch.cat(out, 1)


def ranks(t, z, views, choices):
    ib, iv, aux = views
    raw = cosine(z)
    if t == 2:
        bases = [raw, cosine(centered(z))]
        for (
            center,
            k,
            a,
            b,
            source,
            w,
            ref,
            scale,
            power,
            first,
            resid,
            ratio,
        ) in choices:
            base = bases[center]
            pool = blend(base, iv, a).topk(k, dim=1).indices
            n = aux[ref + "support"]
            weight = w * (n / (n + scale)).pow(power)
            prior = weight * aux[source].gather(1, pool)
            rawib = resid * aux["ibraw"].gather(1, pool)
            x, y = base.gather(1, pool), iv.gather(1, pool)
            start = blend(x, y, first) + ratio * prior + rawib
            score = blend(x, y, b) + prior + rawib
            score.scatter_(1, start.argmax(1, keepdim=True), torch.inf)
            yield pool.gather(1, score.topk(10, dim=1).indices)
        return
    gram = z[:6480] @ z[:6480].T
    for q in choices:
        if t == 0:
            _, source, a, b, alpha, beta, r, m, f, h, tau, early, late, resid = q[:14]
            n = aux[source + "support"]
            rel = 1 - torch.exp(-n / tau)
            delta = (alpha + beta * (n / (n + 3)).square()) * iv
            first_view = tail_view = aux["ibraw"]
            if len(q) == 16:
                # Adjust visual fusion continuously using predicted reference support.
                first_view = blend(aux["ibraw"], aux["ivraw"], q[14] * (1 - rel))
                tail_view = blend(aux["ibraw"], aux["ivraw"], q[15] * (1 - rel))
            initial = blend(raw, first_view, blend(f, a, rel)) - delta
            tail = blend(raw, tail_view, blend(h, b, rel)) - r * delta + resid * ib
        else:
            a, b, m, source, w, ref, pen, early, late, resid = q
            bonus = aux[source] * w + aux[ref] * pen
            initial = blend(raw, iv, a) + bonus
            tail = blend(raw, iv, b) + bonus + resid * aux[source]
        yield rerank(tail, initial, gram, m, early, late)


@torch.inference_mode()
def evaluate(core, work, device, pretrained=False):
    torch.backends.mha.set_fastpath_enabled(False)
    fitted = discriminant(core, device)
    with np.load(core / "text.npz") as data:
        text = [torch.from_numpy(data[k][-3:]).to(device) for k in ("emb", "mask")]
    ranks_by_query = {}
    for j in range(3):
        x, views = dataset(core, j, device, fitted)
        rows = []
        for seed in seeds:
            for v in (variants if j else variants[:1]):
                if pretrained:
                    checkpoint = (
                        core.parent / "weights" / "ccsr" / str(seed) / f"{v}.pt"
                    )
                else:
                    d = work / "runs" / str(seed) / v
                    check_run(d, seed, v)
                    checkpoint = d / "checkpoint.pt"
                obj = torch.load(checkpoint, map_location=device, weights_only=True)
                cfg = obj["config"]
                if (
                    cfg["seed"],
                    cfg["variant"],
                    cfg["tag"],
                    cfg["steps"],
                    cfg["batches"],
                ) != (seed, v, tag, spec["steps"], spec["batch_sha256"][str(seed)]):
                    raise ValueError(f"Unexpected checkpoint metadata: {checkpoint}")
                m = Model(tag, v).to(device).eval()
                m.load_state_dict(obj["state"])
                routes = m.gate(*text)
                assert routes.argmax(1).tolist() == [0, 1, 2]
                rows.append(
                    torch.stack(
                        [
                            next(ranks(t, z, views, [spec["rules"][t]])).short()
                            for t, z in enumerate(m.infer(x, routes))
                        ]
                    )
                    .cpu()
                    .numpy()
                )
        ranks_by_query[f"query{j}"] = np.stack(rows)
        print("Ranked query group", j, len(rows), flush=True)
        del x, views
    np.savez_compressed(work / "ranks.npz", **ranks_by_query)


if __name__ == "__main__":
    evaluate(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        sys.argv[3],
        sys.argv[4:] == ["pretrained"],
    )
