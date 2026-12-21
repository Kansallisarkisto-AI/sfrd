# Harness: run sfrd/lineitems/tests.py without the heavy sfrd/__init__.py imports and without the VRDU dataset.
# Usage: python run.py <repo_dir> [tests.py args...]   (dataset_dir argument is ignored, synthetic data is used)
import os
import random
import runpy
import sys
import types
import zlib
BIG = bool(int(os.environ.get('BIG', '0')))
# ORDERED=1: boxes of a page in reading order (top to bottom, left to right), as OCR gives them, instead of shuffled.
# Units of one field are chained forward in box order, so the head of a field is its earliest box.
ORDERED = bool(int(os.environ.get('ORDERED', '0')))

import cv2
import numpy as np

repo = os.path.abspath(sys.argv[1])
sys.path.insert(0, repo)

# stub the package so that sfrd/__init__.py (torch, numba, SimpleITK, ...) is not executed
pkg = types.ModuleType("sfrd")
pkg.__path__ = [os.path.join(repo, "sfrd")]
sys.modules["sfrd"] = pkg

import sfrd.annotations_vrdu as av  # noqa: E402
from sfrd.lineitems.potentials import BACKGROUND_LABEL  # noqa: E402

FIELDS = ["channel", "program_desc", "program_start_date", "program_end_date", "sub_amount"]
COLS = {"channel": 0.05, "program_desc": 0.15, "program_start_date": 0.45, "program_end_date": 0.58,
        "sub_amount": 0.78}
W, H = 850, 1100


def synth_page(rng, filename, page_idx, template_shift):
    boxes, items = [], []

    def add(label, x, y, w, h):
        box = {"label": label, "x": x, "y": y, "w": w, "h": h, "text": "t", "segments": [[0, 1]]}
        boxes.append(box)
        return box

    # header / footer background lines
    for _ in range(rng.randint(30, 60)):
        add(BACKGROUND_LABEL, rng.uniform(0.03, 0.7), rng.choice([rng.uniform(0.02, 0.2), rng.uniform(0.85, 0.97)]),
            rng.uniform(0.05, 0.3), 0.012)
    # table
    n_rows = rng.randint(10, 35) if not BIG else rng.randint(40, 70)
    y = 0.22 + template_shift
    for _ in range(n_rows):
        item = []
        desc_lines = rng.choice([1, 1, 1, 2, 3])
        for f in FIELDS:
            if f != "program_desc" and rng.random() < 0.05:
                continue  # missing field
            n = desc_lines if f == "program_desc" else 1
            for k in range(n):
                item.append(add(f, COLS[f] + rng.gauss(0, 0.004), y + k * 0.013 + rng.gauss(0, 0.001),
                                rng.uniform(0.04, 0.25 if f == "program_desc" else 0.09), 0.011))
        items.append(item)
        # occasional background line inside the table (e.g. subtotal)
        if rng.random() < 0.15:
            add(BACKGROUND_LABEL, rng.uniform(0.1, 0.6), y + desc_lines * 0.013 + 0.003, 0.2, 0.011)
            y += 0.015
        y += desc_lines * 0.013 + 0.006
        if y > (0.83 if not BIG else 2.0):
            break
    rng.shuffle(boxes)
    if ORDERED:
        boxes.sort(key=lambda box: (round(box["y"] / 0.006), box["x"]))
    return {"filename": filename, "page": page_idx, "boxes": boxes, "line_items": items}


def find_line_item_documents(dataset_dir, min_pages=2, unit="tokens"):
    rng = random.Random(12345)
    docs = []
    for d in range(40):
        n_pages = rng.randint(2, 4) if not BIG else rng.randint(6, 12)
        shift = rng.uniform(-0.02, 0.02)
        pages = [synth_page(rng, f"doc{d}.pdf", p, shift + (0.0 if p == 0 else -0.1)) for p in range(n_pages)]
        docs.append((f"doc{d}.pdf", pages))
    return docs


def add_images(dataset_dir, pages, dpi=100):
    for page in pages:
        img = np.full((H, W, 3), 255, np.uint8)
        r = np.random.default_rng(zlib.crc32(f"{page['filename']}{page['page']}".encode()))
        for box in page["boxes"]:
            x0, y0 = int(box["x"] * W), int(box["y"] * H)
            x1, y1 = int((box["x"] + box["w"]) * W), int((box["y"] + box["h"]) * H)
            for xx in range(x0, x1, 7):  # fake glyphs
                cv2.rectangle(img, (xx, y0 + int(r.integers(0, 3))), (xx + 4, y1), (30, 30, 30), -1)
        page["image"] = img
    return pages


av.find_line_item_documents = find_line_item_documents
av.add_images = add_images

script = os.path.join(repo, "sfrd", "lineitems", "tests.py")
sys.argv = [script] + sys.argv[2:]
runpy.run_path(script, run_name="__main__")
