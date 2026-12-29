import csv
import json
import tarfile
import hashlib
from collections import Counter
from common import ROOT, sha


def verify(data, scope):
    files = json.loads((ROOT / "files.json").read_text())
    for rel, digest in files.items():
        if scope == "pretrained" and not (
            rel.startswith("core/") or rel.startswith("weights/ccsr/")
        ):
            continue
        if scope == "inst" and not rel.startswith("weights/inst/"):
            continue
        if scope == "replay" and rel not in (
            "core/index.csv",
            "core/baselines.npz",
            "replay/ranks.npz",
        ):
            continue
        if scope == "core" and not rel.startswith("core/"):
            continue
        if (
            scope == "images"
            and rel != "core/index.csv"
            and not rel.startswith("images/")
        ):
            continue
        path = data / rel
        if not path.is_file() or sha(path) != digest:
            raise ValueError(
                f"Missing or corrupt file: {path}. Check download and Git LFS."
            )
    print("SHA-256 OK", scope, flush=True)


def images(data):
    expected = {}

    def add(name, digest):
        assert expected.setdefault(name, digest) == digest

    with (data / "core/index.csv").open() as f:
        for row in csv.DictReader(f):
            add(row["file"], row["image_sha256"])
            if row["coco_id"]:
                add(f"coco/{int(row['coco_id']):012}.jpg", row["photo_sha256"])
            if row["style_id"]:
                add(
                    f"wikiart/style_{int(row['style_id']):02}_{int(row['reference']):02}.jpg",
                    row["reference_sha256"],
                )
    print(Counter(f.split("/")[0] for f in expected))
    for path in sorted((data / "images").glob("*.tar")):
        with tarfile.open(path, "r|") as tar:
            for item in tar:
                if not item.isfile() or item.name not in expected:
                    raise ValueError(item.name)
                if hashlib.sha256(
                    tar.extractfile(item).read()
                ).hexdigest() != expected.pop(item.name):
                    raise ValueError(item.name)
    if expected:
        raise ValueError(f"{len(expected)} images missing")
    print("All indexed images verified")
