"""Render indexed examples with published InST attention parameters."""

import argparse
import csv
import random
import hashlib
import json
import sys
from pathlib import Path
from collections import defaultdict
import torch
import numpy as np
from PIL import Image
from omegaconf import OmegaConf

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", type=Path, default=root.parent / "hf")
parser.add_argument("--sources", type=Path, required=True)
parser.add_argument("--inst", type=Path, required=True)
parser.add_argument("--sd", type=Path, required=True)
parser.add_argument(
    "--split",
    choices=[
        "train",
        "main_gallery",
        "gallery",
        "queries",
        "query0",
        "query1",
        "query2",
    ],
    default="queries",
)
parser.add_argument("--style", type=int, choices=range(27))
parser.add_argument("--limit", type=int)
parser.add_argument("--batch-size", type=int, default=20)
parser.add_argument("--out", type=Path, default=root / "rendered")
args = parser.parse_args()
if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
    parser.error("Use positive counts")
if any(
    args.out.resolve().is_relative_to(p.resolve()) for p in (args.data, args.sources)
):
    parser.error("Use a separate output folder")
sys.path.insert(0, str(args.inst.resolve()))
from ldm.models.diffusion.ddim import DDIMSampler
from ldm.util import instantiate_from_config


def checked(p, digest):
    with p.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch: {p}")
    return p


files = json.loads((root / "files.json").read_text())
with checked(args.data / "core/index.csv", files["core/index.csv"]).open() as f:
    rows = [
        r
        for r in csv.DictReader(f)
        if (
            r["split"] == args.split
            or (args.split == "queries" and r["split"].startswith("query"))
        )
        and (args.style is None or int(r["style_id"]) == args.style)
    ]
if args.split == "queries":
    rows.sort(key=lambda r: (int(r["style_id"]), int(r["index"]), r["split"]))
rows = rows[: args.limit]
groups = defaultdict(list)
for r in rows:
    r["seed"] = int(r["inst_seed"])
    r["content"] = checked(args.sources / "coco" / r["coco_name"], r["photo_sha256"])
    r["style"] = checked(
        args.sources / "wikiart" / r["wikiart_name"], r["reference_sha256"]
    )
    groups[int(r["style_id"]), int(r["reference"])].append(r)
if not groups:
    raise ValueError("No matching images")
checked(args.sd, "fe4efff1e174c627256e44ec2991ba279b3816e364b49f9be2abc0b3ff3f8556")
strength = 0.5


def seed(i):
    torch.manual_seed(i)
    random.seed(i)
    np.random.seed(i)


def load(p):
    with Image.open(p) as im:
        a = np.asarray(
            im.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS),
            dtype=np.float32,
        )
    return torch.tensor(a, device="cuda").permute(2, 0, 1).unsqueeze(0) / 127.5 - 1


seed(23 + int(rows[0]["style_id"]))
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
conf = OmegaConf.load(args.inst / "configs/stable-diffusion/v1-finetune.yaml")
m = instantiate_from_config(conf.model)
state = torch.load(args.sd, map_location="cpu", weights_only=False)["state_dict"]
state = {
    k.replace(
        "cond_stage_model.transformer.text_model.", "cond_stage_model.transformer."
    ): v
    for k, v in state.items()
}
missing, extra = m.load_state_dict(state, strict=False)
assert all(
    k.startswith(("cond_stage_model.image_encoder", "embedding_manager."))
    for k in missing
), missing[:5]
print("loaded", len(missing), extra[:4])
del state
m.cuda()
a = m.embedding_manager.attention
m.learning_rate = 1e-4
m.eval()
sampler = DDIMSampler(m)
sampler.make_schedule(ddim_num_steps=50, ddim_eta=0.0, verbose=False)
from ldm.modules.attention import CrossAttention
from torch.nn.functional import scaled_dot_product_attention


def attention(self, x, context=None, mask=None):
    assert mask is None
    context = x if context is None else context
    b, n, d = x.shape

    def split(t):
        return t.reshape(b, -1, self.heads, t.size(-1) // self.heads).transpose(1, 2)

    y = scaled_dot_product_attention(
        split(self.to_q(x)), split(self.to_k(context)), split(self.to_v(context))
    )
    return self.to_out(y.transpose(1, 2).reshape(b, n, -1))


CrossAttention.forward = attention


@torch.no_grad()
def render(batch):
    def encode(image):
        return m.get_first_stage_encoding(m.encode_first_stage(image))

    def stats(x):
        return x.mean((2, 3), keepdim=True), (x.var((2, 3), keepdim=True) + 1e-5).sqrt()

    xs = []
    noises = []
    for row in batch:
        seed(row["seed"])
        z = encode(load(row["content"]))
        mu, std = stats(z)
        xs.append((z - mu) / std * sig + mean)
        noises.append(torch.randn_like(z))
    x = torch.cat(xs)
    t = torch.full((len(batch),), int(1000 * strength), device="cuda", dtype=torch.long)
    with torch.autocast("cuda", dtype=torch.float16):
        cc = cond.repeat(len(batch), 1, 1)
        eps = m.apply_model(m.q_sample(x_start=x, t=t, noise=torch.cat(noises)), t, cc)
        enc = sampler.stochastic_encode(x, t, use_original_steps=True, noise=eps)
        result = sampler.decode(
            enc,
            cc,
            int(50 * strength),
            unconditional_guidance_scale=10.0,
            unconditional_conditioning=uc.repeat(len(batch), 1, 1),
        )
    for row, z in zip(batch, result):
        rgb = m.decode_first_stage(z[None].float())
        assert torch.isfinite(rgb).all()
        pix = ((rgb[0].permute(1, 2, 0) + 1) * 127.5).clamp(0, 255).byte().cpu().numpy()
        assert pix.std() > 1
        path = args.out / row["file"]
        path.parent.mkdir(exist_ok=True, parents=True)
        Image.fromarray(pix).save(path, "JPEG", quality=95)
        print(
            path,
            (
                "exact"
                if hashlib.sha256(path.read_bytes()).hexdigest() == row["image_sha256"]
                else "different JPEG"
            ),
            flush=True,
        )


for (S, ref), part in groups.items():
    key = f"weights/inst/style_{S:02}_{ref:02}.pt"
    w = torch.load(
        checked(args.data / key, files[key]), map_location="cpu", weights_only=True
    )
    if w["step"] != 500:
        raise ValueError(key)
    a.load_state_dict(w["attention"], strict=True)
    style = load(part[0]["style"])
    with torch.no_grad():
        seed(20261224 + S)
        latent = m.get_first_stage_encoding(m.encode_first_stage(style))
        mean = latent.mean((2, 3), keepdim=True)
        sig = (latent.var((2, 3), keepdim=True) + 1e-5).sqrt()
        cond = m.get_learned_conditioning(["*"], style)
        uc = m.get_learned_conditioning([""], style)
    for i in range(0, len(part), args.batch_size):
        render(part[i : i + args.batch_size])
