"""Reproduce Tables 1, 2 and 4 from fixed features or saved rankings."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import json
from common import ROOT
from verify import verify, images
from launch import launch


def main():
    if not __debug__:
        raise RuntimeError("Run Python without -O so that data checks are enabled.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action",
        choices=[
            "all",
            "train",
            "evaluate",
            "pretrained",
            "replay",
            "report",
            "check",
            "images",
            "inst",
        ],
    )
    p.add_argument(
        "--data",
        type=Path,
        default=ROOT.parent / "hf",
        help="Dataset root containing core/",
    )
    p.add_argument(
        "--out",
        type=Path,
        help="Working directory. Default: output/, pretrained/ or replay/ under the code directory",
    )
    p.add_argument(
        "--gpus",
        default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
        help="Comma-separated CUDA IDs. One training job per GPU.",
    )
    p.add_argument(
        "--no-pdf",
        action="store_true",
        help="Skip PDF generation, e.g. on a training server.",
    )
    p.add_argument(
        "--cpu", action="store_true", help="Use CPU for pretrained or evaluate."
    )
    args = p.parse_args()
    if args.cpu and args.action not in {"pretrained", "evaluate"}:
        p.error("--cpu applies to pretrained and evaluate only.")
    action = args.action
    data = args.data.resolve()
    core = data / "core"
    work = (
        args.out or ROOT / (action if action in {"replay", "pretrained"} else "output")
    ).resolve()
    if work in [ROOT, ROOT / "results"] or work.is_relative_to(data):
        p.error("Choose an output directory outside the data and reference files.")
    if action != "report":
        verify(
            data,
            action if action in {"replay", "images", "pretrained", "inst"} else "core",
        )
    if action == "images":
        images(data)
        return
    if action in {"check", "inst"}:
        return
    work.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        NVIDIA_TF32_OVERRIDE="0",
        OMP_NUM_THREADS="12" if args.cpu else "2",
        OPENBLAS_NUM_THREADS="1",
    )
    devices = [i.strip() for i in args.gpus.split(",") if i.strip()]
    if not args.cpu and action in {"train", "all", "evaluate", "pretrained"}:
        if not devices or len(set(devices)) != len(devices):
            p.error("Specify distinct CUDA IDs.")
        import torch

        if not torch.cuda.is_available():
            p.error("CUDA unavailable. For CPU inference use pretrained --cpu.")
    if action in {"train", "all"}:
        launch(core, work, devices)
        if action == "train":
            return
    if action in {"all", "evaluate", "pretrained"}:
        subprocess.run(
            [
                sys.executable,
                "-Bu",
                ROOT / "retrieval.py",
                core,
                work,
                "cpu" if args.cpu else "cuda",
                action,
            ],
            check=True,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES="" if args.cpu else devices[0]),
        )
    if action == "report":
        obj = json.loads((work / "metrics.json").read_text())
    else:
        from metrics import score

        rankfile = (
            data / "replay/ranks.npz" if action == "replay" else work / "ranks.npz"
        )
        obj = score(core, rankfile, work)
    if not args.no_pdf:
        from report import render

        render(obj, work)
    import numpy as np

    ref = json.loads((ROOT / "results/metrics.json").read_text())
    for group in ["main", "table4"]:
        assert set(ref[group]) == set(obj[group])
        delta = np.array([np.array(obj[group][k]) - v for k, v in ref[group].items()])
        print(
            f"{group}: {delta.size} values, max absolute difference {np.abs(delta).max():.8f} pp"
        )
        if action == "replay":
            np.testing.assert_allclose(delta, 0, atol=1e-9, rtol=0)
    print("Output", work)


if __name__ == "__main__":
    main()
