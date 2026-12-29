import itertools
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from common import ROOT, seeds, variants


def launch(core, work, devices):
    jobs = list(itertools.product(seeds, variants))

    def worker(i):
        for s, v in jobs[i :: len(devices)]:
            subprocess.run(
                [sys.executable, "-Bu", ROOT / "train.py", core, work, str(s), v],
                check=True,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=devices[i]),
            )

    with ThreadPoolExecutor(len(devices)) as pool:
        list(pool.map(worker, range(len(devices))))
