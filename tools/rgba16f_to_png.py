#!/usr/bin/env python3
"""rgba16f_to_png.py — a dump of the plugin (width x height RGBA half floats, top row first) as a PNG to look at.

    tools/rgba16f_to_png.py DUMP.json            both files of that dump, next to it
    tools/rgba16f_to_png.py FILE.rgba16f W H     one file

The dumps are the game's own values: scene-linear for an HDR input. They are brought to the screen with one exposure for
both files of a dump (the «in» file's mean luma to mid grey), a soft shoulder and the sRGB curve, so that «in» and «out»
can be compared side by side. Needs numpy and Pillow."""
import json
import os
import sys

import numpy as np
from PIL import Image


def load(path, w, h):
    a = np.fromfile(path, dtype=np.float16)
    if a.size != w * h * 4:
        raise SystemExit("%s: %d values, expected %d (%dx%d RGBA)" % (path, a.size, w * h * 4, w, h))
    return np.nan_to_num(a.astype(np.float32).reshape(h, w, 4)[:, :, :3], nan=0.0, posinf=64.0, neginf=0.0).clip(0.0, 64.0)


def exposure(rgb):
    luma = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    mean = float(np.exp(np.mean(np.log(np.maximum(luma, 1e-4)))))
    return 0.18 / max(mean, 1e-4)


def to_png(rgb, gain, out):
    v = rgb * gain
    v = v / (1.0 + v)                      # a shoulder: nothing clips
    v = np.where(v <= 0.0031308, v * 12.92, 1.055 * np.power(np.maximum(v, 1e-8), 1.0 / 2.4) - 0.055)
    Image.fromarray((v.clip(0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), "RGB").save(out)
    print(out)


def main():
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        meta = json.load(open(sys.argv[1]))
        base = sys.argv[1][:-5]
        w, h = int(meta["width"]), int(meta["height"])
        first = load(base + "-in.rgba16f", w, h)
        gain = exposure(first)
        to_png(first, gain, base + "-in.png")
        to_png(load(base + "-out.rgba16f", w, h), gain, base + "-out.png")
    elif len(sys.argv) == 4:
        w, h = int(sys.argv[2]), int(sys.argv[3])
        rgb = load(sys.argv[1], w, h)
        to_png(rgb, exposure(rgb), os.path.splitext(sys.argv[1])[0] + ".png")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
