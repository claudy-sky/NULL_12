"""Tiny helper for building .ipynb files from cell lists."""
import json
import os
import textwrap


def md(src: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": _splitlines(textwrap.dedent(src).strip("\n") + "\n"),
    }


def code(src: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": _splitlines(textwrap.dedent(src).strip("\n") + "\n"),
    }


def _splitlines(s: str):
    lines = s.splitlines(keepends=True)
    return lines if lines else [""]


def write_nb(path: str, cells: list, kernel_display: str = "Python 3"):
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": kernel_display,
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10",
                "mimetype": "text/x-python",
                "file_extension": ".py",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(nb, f, indent=1)
        f.write("\n")
    print("wrote", path)


# ---------- common headers ---------------------------------------------------

CPU_HEADER = """
import os, sys, random, datetime, json
import numpy as np, torch
from google.colab import drive
drive.mount('/content/drive')
DRIVE_ROOT = '/content/drive/MyDrive/creative-research/Phase3.1'

SEED_BASE = 42
os.environ["PYTHONHASHSEED"] = str(SEED_BASE)
random.seed(SEED_BASE); np.random.seed(SEED_BASE)
torch.manual_seed(SEED_BASE)
torch.set_default_dtype(torch.float32)

print('time   :', datetime.datetime.now().isoformat())
print('torch  :', torch.__version__)
"""

GPU_HEADER = """
import os, sys, random, datetime, json
import numpy as np, torch
from google.colab import drive
drive.mount('/content/drive')
DRIVE_ROOT = '/content/drive/MyDrive/creative-research/Phase3.1'

SEED_BASE = 42                                 # nb02/nb03/nb05 loop SEEDS = [42, 137, 2025]
os.environ["PYTHONHASHSEED"] = str(SEED_BASE)
random.seed(SEED_BASE); np.random.seed(SEED_BASE)
torch.manual_seed(SEED_BASE); torch.cuda.manual_seed_all(SEED_BASE)

# Speed-prioritized CUDA settings (intentionally NOT deterministic):
torch.backends.cudnn.benchmark     = True      # autotune fastest kernel per shape
torch.backends.cudnn.deterministic = False
torch.set_default_dtype(torch.float32)

DEVICE = torch.device('cuda')
assert torch.cuda.is_available(),         'GPU runtime required'
assert 'T4' in torch.cuda.get_device_name(0), \\
    f'T4 required, got {torch.cuda.get_device_name(0)}; reset runtime to T4'

print('GPU    :', torch.cuda.get_device_name(0))
print('torch  :', torch.__version__)
print('cudnn  :', torch.backends.cudnn.version())
print('CUDA   :', torch.version.cuda)
print('time   :', datetime.datetime.now().isoformat())
"""
