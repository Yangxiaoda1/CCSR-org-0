import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from common import check_run, sha, spec, seeds, tag, variants, training_files
from model import Model, prepare, paper_loss

GATE_LR = spec["gate"]["joint_lr"]


def batches(seed, steps, refs):
    rng = np.random.default_rng(seed)
    # Four sources. First 12960 rows are training renders; then 8000 photos and 54 paintings.
    order = np.arange(steps) % 6
    tasks = np.array([0, 1, 2, 0, 1, 2], dtype="int64")[order]
    ix = np.zeros((steps, 27, 2), dtype="int64")
    for j in range(6):
        n = int((order == j).sum())
        count = 27 if j == 1 else (2160 if j in [2, 5] else 80 if j in [0, 3] else 27)
        if count == 2160:
            nc, ns = (3, 9) if j == 2 else (9, 3)
            cats = rng.random((n, 80)).argsort(1)[:, :nc]
            styles = rng.random((n, 27)).argsort(1)[:, :ns]
            base = (cats[:, :, None] * 27 + styles[:, None, :]).reshape(n, 27)
        else:
            base = rng.random((n, count)).argsort(1)[:, :27]

        def rand(k):
            return rng.integers(0, k, (n, 27))

        def pair(k):
            left = rand(k)
            return left, (left + rand(k - 1) + 1) % k

        if j == 0:
            a, b = pair(100)
            start = 12960 + base * 100
            x, y = start + a, start + b
        if j == 1:
            a, b = pair(2)
            start = 12960 + 8000 + base * 2
            x, y = start + a, start + b
        if j in [2, 5]:
            start = base // 27 * 162 + base % 27
            x = start + rand(6) * 27
            y = start + rand(6) * 27
        if j == 3:
            a, b = pair(6)
            c, d = pair(27)
            x = base * 162 + a * 27 + c
            y = base * 162 + b * 27 + d
        if j == 4:
            a, b = pair(80)
            x = a * 162 + rand(6) * 27 + base
            y = b * 162 + rand(6) * 27 + base
        if j in [2, 4, 5]:
            # Uniformly sample a different artwork under the same style.
            bad = refs[x] == refs[y]
            while bad.any():
                y[bad] = (
                    y[bad]
                    - (y[bad] // 27 % 6) * 27
                    + 27 * rng.integers(0, 6, int(bad.sum()))
                )
                bad = refs[x] == refs[y]
            assert (refs[x] != refs[y]).all() and (x // 27 != y // 27).all()
        ix[order == j] = np.stack([x, y], 2)
    ix = ix.reshape(steps, 54)
    assert (np.diff(np.sort(ix, axis=1), axis=1) > 0).all()
    labels = np.arange(12960).reshape(80, 6, 27)
    cat = labels // 162
    style = labels % 27
    all_labels = np.concatenate(
        [
            np.stack([cat, style, cat * 27 + style], -1).reshape(-1, 3),
            np.asarray([[i // 100, -1, -1] for i in range(8000)]),
            np.asarray([[-1, i // 2, -1] for i in range(54)]),
        ]
    )
    lab = all_labels[ix, tasks[:, None]]
    assert (
        (lab >= 0).all()
        and (lab[:, ::2] == lab[:, 1::2]).all()
        and (np.diff(np.sort(lab[:, ::2], axis=1), axis=1) > 0).all()
    )
    # One labeled instruction for each intent, per update.
    text_ids = 80 * np.arange(3) + rng.integers(0, 80, (steps, 3))
    assert (lab[:, :, None] == lab[:, None, :]).sum(2).min() == 2 and (
        lab[:, :, None] == lab[:, None, :]
    ).sum(2).max() == 2
    return np.concatenate(
        [ix, text_ids[np.arange(steps), tasks, None], tasks[:, None]], axis=1
    )


def learn_gate(model, obj):
    cfg = spec["gate"]
    n = cfg["training_text_count"]
    assert (
        n == 240
        and len(obj["texts"]) == 243
        and not set(obj["texts"][:n]) & set(obj["texts"][n:])
    )
    inputs = obj["emb"][:n].cuda(), obj["mask"][:n].cuda()
    targets = torch.arange(3, device="cuda").repeat_interleave(80)
    params = [
        p
        for module in [model.down, model.encoder, model.out]
        for p in module.parameters()
    ]
    optimizer = torch.optim.Adam(params, lr=cfg["lr"], fused=True)
    history = []
    for step in range(cfg["steps"]):
        optimizer.zero_grad(set_to_none=True)
        logits = model.logits(*inputs)
        loss = F.cross_entropy(logits, targets, label_smoothing=cfg["smoothing"])
        loss.backward()
        optimizer.step()
        history.append(
            torch.stack([loss.detach(), (logits.argmax(1) == targets).float().mean()])
        )
    with torch.no_grad():
        weights = model.gate(*inputs)
        # Eq. 8 reduces to the precomputed pairing only for correct training routes.
        assert torch.equal(weights.argmax(1), targets), "training route mismatch"
    return weights, torch.stack(history).cpu().numpy()


def train(core, work, seed, v):
    steps = spec["steps"]
    assert v in variants and seed in seeds and spec["batch"] == 54
    torch.manual_seed(seed)
    dest = work / "runs" / str(seed) / v
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "config.json").exists():
        check_run(dest, seed, v)
        print("Already trained", seed, v)
        return
    x = torch.from_numpy(np.load(core / "train.npy"))
    assert x.shape == (21014, 1792)
    mean = torch.zeros(1792)
    inputs = prepare(x.cuda(), mean.cuda())
    seq = batches(seed, steps, np.load(core / "train_refs.npy"))
    assert (
        hashlib.sha256(seq.tobytes()).hexdigest() == spec["batch_sha256"][str(seed)]
    ), "Batch order differs"
    plan = torch.as_tensor(seq, device="cuda")
    batch = torch.empty(56, dtype=torch.long, device="cuda")
    obj = {"texts": json.loads((core / "instructions.json").read_text())}
    with np.load(core / "text.npz") as data:
        obj.update({k: torch.from_numpy(data[k]) for k in data.files})
    m = Model(tag, v).cuda()
    num = sum(p.numel() for p in m.parameters() if p.requires_grad)
    trained_gate, history = learn_gate(m, obj)
    assert np.isfinite(history).all()
    np.save(dest / "gate.npy", history)
    print(seed, v, "gate", history[0], history[-1], flush=True)
    text_x = obj["emb"][:240].cuda()
    text_mask = obj["mask"][:240].cuda()
    gate_params = [q for mod in (m.down, m.encoder, m.out) for q in mod.parameters()]
    gate_ids = {id(q) for q in gate_params}
    initial = [q.detach().clone() for q in gate_params]
    opt = torch.optim.Adam(
        [
            dict(
                params=[
                    q
                    for q in m.parameters()
                    if q.requires_grad and id(q) not in gate_ids
                ],
                lr=spec["lr"],
            ),
            dict(params=gate_params, lr=GATE_LR),
        ],
        lr=spec["lr"],
        capturable=True,
        fused=True,
    )
    y = torch.arange(54, device="cuda")
    pos = y ^ 1
    diag = torch.eye(54, dtype=torch.bool, device="cuda")
    other = y[:, None] == pos[None, :]
    negative = ~(diag | other)

    def step():
        opt.zero_grad(set_to_none=True)
        tx = batch[54:55]
        w = m.gate(text_x[tx], text_mask[tx])
        z = m.train_embedding(inputs[batch[:54]], w)
        sim = z @ z.T
        if v == "wo_CO":
            # Same number of anchor terms, a balanced L1 on binary similarities.
            ret = ((1 - sim).abs() * (diag | other)).sum() + 2 * (
                sim.abs() * negative
            ).sum() / 52
        else:
            ret = paper_loss(sim, y, pos, diag, other)
        theta = m.prompt.square().sum()
        distance = (m.prompt[0] - m.prompt[1]).abs().sum()
        penalty = (0 if v == "wo_RE" else m.gamma) * theta - distance
        loss = ret + penalty
        loss.backward()
        opt.step()
        return torch.stack(
            [
                loss.detach(),
                ret.detach(),
                theta.detach(),
                distance.detach(),
                w.argmax().float(),
                *w.detach()[0].unbind(),
                m.out.weight.grad.detach().norm(),
            ]
        )

    start = time.time()
    logs = torch.empty((steps, 9), device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for i in range(10):
            batch.copy_(plan[i])
            logs[i].copy_(step())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            stats = step()
        for i in range(10, steps):
            batch.copy_(plan[i])
            graph.replay()
            logs[i].copy_(stats)
            if (i + 1) % 5000 == 0:
                print(tag, seed, v, i + 1, logs[i].cpu().tolist(), flush=True)
    torch.cuda.current_stream().wait_stream(stream)
    assert all(int(z["step"].item()) == steps for z in opt.state.values())
    log = logs.cpu().numpy()
    assert np.isfinite(log).all() and np.array_equal(log[:, 4], seq[:, -1])
    assert not m.joint.any() and (m.prompt.norm() > 0).item() == (v != "wo_PR")
    moved = [float((a - b.detach()).norm()) for a, b in zip(initial, gate_params)]
    with torch.no_grad():
        routes = m.gate(obj["emb"][-3:].cuda(), obj["mask"][-3:].cuda())
        print(
            "route and updates",
            routes.tolist(),
            min(moved),
            float(log[:, 8].mean()),
            flush=True,
        )
    assert routes.argmax(1).tolist() == [0, 1, 2]
    assert min(moved) > 0 and np.count_nonzero(log[:, 8]) == steps
    conf = dict(
        gate_lr=GATE_LR,
        gate_pretrain=spec["gate"]["steps"],
        gate_deltas=moved,
        gate_grad_mean=float(log[:, 8].mean()),
        gate_grad_nonzero_steps=int(np.count_nonzero(log[:, 8])),
        routes=routes.tolist(),
        tag=tag,
        seed=seed,
        variant=v,
        steps=steps,
        lr=spec["lr"],
        tau=spec["tau"],
        gamma=m.gamma,
        batch=54,
        files=training_files(),
        batches=hashlib.sha256(seq.tobytes()).hexdigest(),
        gate_sha=sha(dest / "gate.npy"),
        gate_outputs=hashlib.sha256(trained_gate.cpu().numpy().tobytes()).hexdigest(),
        seconds=time.time() - start,
        parameters=num,
    )
    np.save(dest / "loss.npy", log)
    conf["loss_sha"] = sha(dest / "loss.npy")
    torch.save(
        dict(config=conf, mean=mean, state=m.state_dict()), dest / "checkpoint.pt"
    )
    conf["weight_sha"] = sha(dest / "checkpoint.pt")
    (dest / "config.json").write_text(json.dumps(conf, indent=2))
    print(
        "verified",
        tag,
        seed,
        v,
        round(conf["seconds"], 2),
        conf["gate_outputs"],
        flush=True,
    )


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    train(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
