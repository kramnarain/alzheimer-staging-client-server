"""
Send generated pictures that contain no brain to the running server.

    python synthetic_inputs.py --mode mambad

Output: results/probe_<mode>.json.
"""
import argparse
import json
import os
import tempfile

import numpy as np
from PIL import Image, ImageDraw

import batch_eval

SIZE = 224


def pictures():
    rng = np.random.default_rng(42)

    def grey(a):
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))

    disc = Image.new("L", (SIZE, SIZE), 0)
    ImageDraw.Draw(disc).ellipse([32, 32, 192, 192], fill=200)
    board = ((np.indices((SIZE, SIZE)) // 28).sum(0) % 2) * 255
    return [
        ("Uniform black", grey(np.zeros((SIZE, SIZE)))),
        ("Uniform mid-grey", grey(np.full((SIZE, SIZE), 128))),
        ("Uniform white", grey(np.full((SIZE, SIZE), 255))),
        ("Uniform random noise", grey(rng.uniform(0, 255, (SIZE, SIZE)))),
        ("Horizontal intensity ramp", grey(np.tile(np.linspace(0, 255, SIZE), (SIZE, 1)))),
        ("Chequerboard", grey(board)),
        ("Filled disc", disc),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:5000")
    ap.add_argument("--mode", required=True, choices=["mambad", "ensemble"])
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, image in pictures():
            path = os.path.join(tmp, "probe.png")
            image.save(path)
            r = batch_eval.post_image(args.server, path, 120)
            results.append(dict(name=name, view=r["view"], top=r["stage"],
                                conf=r["confidence"], margin=r["margin"],
                                uncertain=r["uncertain"], code=r["hardware_stage"]))
            print(results[-1])
    with open(os.path.join(args.out_dir, f"probe_{args.mode}.json"), "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
