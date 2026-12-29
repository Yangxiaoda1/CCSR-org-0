import csv, json
import numpy as np
from common import seeds, variants

tasks = ["Content", "Style", "Style-Content"]
METRICS = ["mAP@1", "mAP@5", "mAP@10", "Recall@1", "Recall@5", "Recall@10"]


def per_query(rank, g, q):
    assert rank.shape == (3, 2160, 10) and rank.dtype.kind in "iu"
    assert (
        rank.min() >= 0
        and rank.max() < len(g)
        and (np.diff(np.sort(rank), axis=-1) > 0).all()
    )
    h = np.stack([g[a, i] == q[:, i, None] for i, a in enumerate(rank)])
    p = h.cumsum(-1) / np.arange(1, 11)
    ks = (1, 5, 10)
    ap = [(h[..., :k] * p[..., :k]).sum(-1) / h[..., :k].sum(-1).clip(1) for k in ks]
    hit = [h[..., :k].any(-1) for k in ks]
    return 100 * np.stack(ap + hit, -1)


def score(core, rankfile, out):
    with (core / "index.csv").open() as f:
        rows = list(csv.DictReader(f))

    def labels(split):
        sub = [r for r in rows if r["split"] == split]
        assert all(int(r["index"]) == i for i, r in enumerate(sub))
        c, s = [np.array([int(r[k]) for r in sub]) for k in ("content_id", "style_id")]
        return np.stack([c, s, 27 * c + s], axis=1)

    blocks = []
    scores = {}
    log = []
    for j in range(3):
        g = labels("main_gallery" if j == 0 else "gallery")
        q = labels(f"query{j}")
        assert g.shape == (6480, 3) and q.shape == (2160, 3)
        assert np.array_equal(np.repeat(np.sort(q[:, 2]), 3), np.sort(g[:, 2]))
        if not j:
            with np.load(core / "baselines.npz") as base:
                for k, a in base.items():
                    scores[k] = per_query(np.stack([a] * 3), g, q).mean(1).tolist()
        with np.load(rankfile) as ranks:
            ix = ranks[f"query{j}"]
        assert ix.shape == (20 if j else 5, 3, 2160, 10)
        block = np.stack([per_query(a, g, q).mean(1) for a in ix]).reshape(5, -1, 3, 6)
        blocks.append(block)
        for seed, arm in zip(seeds, block):
            for variant, values in zip(variants, arm):
                for task, metrics in zip(tasks, values):
                    log.append([j, seed, variant, task, *metrics])
    scores["CCSR"] = blocks[0].mean(0)[0].tolist()
    ablation = dict(zip(variants, np.stack(blocks[1:]).mean((0, 1)).tolist()))
    result = {"main": scores, "table4": ablation}
    (out / "metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    with (out / "seeds.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["query", "seed", "variant", "task", *METRICS])
        writer.writerows(log)
    return result
