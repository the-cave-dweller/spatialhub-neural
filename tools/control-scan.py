#!/usr/bin/env python3
"""control-scan.py — what each setting of the look does to one frame, measured: the network run on a still picture at a
list of settings, each result kept as a PNG and as a row of numbers.

    tools/control-scan.py LAYER.so FRAME.rgba16f OUT [--size 1920x1080] [--gpu NAME] [--points FILE | --profiles DIR]
                          [--only NAME,...] [--raw]

LAYER.so is SpatialHub's VkLayer_odysseyvk_capa.so (a build with capa/neural_hook.h); FRAME.rgba16f is a picture as a
game hands it to its upscaler, width x height RGBA half floats (a dump of this plugin: with `network = off` and
`debug = identity` the «out» file of a dump is the game's own frame). It runs tests/hold_test once per point, through
tests/run_hold_test.sh: a temporary home, no window, the user's own model. Every point is a still with no history and
the same noise, so two runs of one point give the same picture; `history = 0` and `compare = off` go first in every
point's settings and a point may say otherwise.

A points file is lines of `name: key = value; key = value; ...` (# starts a comment). --profiles takes a folder of
profiles instead (profiles/ here: the looks the plugin comes with), each file a point with its own lines, after the
frame itself and the strength presets. Without either, the built-in list: the grid of local tone and local structure,
the skin, the auto mask, the styles, the intensity, the exposure, the colour strength, the model's resolution, the
passes, and the presets by name.

Numbers (OUT/scan.csv, and OUT/scan.md as a table), all on display code values of 0..255 of the display proxy the
network itself is given (scene value 1 is white, a shoulder above 0.75, the sRGB curve): not what the game's own tone
curve will put on the screen, which comes after, but near it where the game's white is about 1.
    mae          mean |result - frame|, a channel
    low, high    RMS of the change below and above a Gaussian of sigma 6 px: light and tone / detail
    shadow, mid, highlight   mean luminance over the frame's darkest quarter, middle half and brightest quarter
    chroma       mean Oklab chroma x 100: saturation
    warm         mean Oklab b x 100: towards yellow (+) or blue (-)
    r-b          mean red minus mean blue
This is the counterpart, for this plugin's own controls, of the control response scan of musubi-tuner's DLSS-NR guide
(read for its method; no code of it is here). Needs numpy and Pillow. docs/DESIGN.md, section 15."""
import argparse
import csv
import glob
import os
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def builtin_points():
    pts = [("frame", "enabled = 1; network = off; debug = identity")]
    grid = [0, 0.25, 0.5, 0.75, 1, 1.5]
    for t in grid:
        for s in grid:
            pts.append(("tone%.2f-structure%.2f" % (t, s), "local_tone = %g; local_structure = %g" % (t, s)))
    for k in (0, 0.5, 1):
        pts.append(("skin%.1f" % k, "skin_structure = %g" % k))
    pts.append(("automask-off", "auto_mask = 0"))
    pts.append(("automask-off-remix", "preset = remix; auto_mask = 0"))
    for st in ("natural", "cinematic"):
        pts.append(("style-" + st, "style = " + st))
        pts.append(("style-%s-tone0.30" % st, "style = %s; local_tone = 0.3" % st))
    for i in (0, 0.25, 0.5, 0.75, 1.25, 1.5, 2):
        pts.append(("intensity%.2f" % i, "intensity = %g" % i))
    for e in (0.25, 0.5, 2, 4):
        pts.append(("exposure%.2f" % e, "exposure = %g" % e))
        pts.append(("exposure%.2f-remix-natural" % e, "preset = remix; style = natural; exposure = %g" % e))
    for c in (0, 0.5):
        pts.append(("colour%.1f" % c, "color_strength = %g" % c))
    for r in (0.667, 0.5, 0.333):
        pts.append(("resolution%.3f" % r, "model_resolution = %g" % r))
        pts.append(("resolution%.3f-remix-natural" % r, "preset = remix; style = natural; model_resolution = %g" % r))
    pts.append(("passes2", "passes = 2"))
    pts.append(("passes2-second-half", "passes = 2; pass2_scale = 0.5"))
    pts.append(("passes2-second-0.5", "passes = 2; pass2_intensity = 0.5"))
    pts.append(("passes3", "passes = 3"))
    for p in ("light", "moderate", "reference", "overdrive", "remix"):
        pts.append(("preset-" + p, "preset = " + p))
    pts.append(("spatialhub", "preset = remix; style = natural"))
    return pts


def read_points(path):
    pts = []
    for line in open(path, encoding="utf-8"):
        line = line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        name, rest = line.split(":", 1)
        pts.append((name.strip(), rest.strip()))
    return pts


def read_profiles(folder):
    """the looks in a folder of profiles, in their own order; `order` is the list's, where it acts is not a look, and a
    scan is of stills (the history a profile asks for needs frames that follow each other)"""
    found = []
    for path in sorted(glob.glob(os.path.join(folder, "*.conf"))):
        order, lines = 100, []
        for line in open(path, encoding="utf-8"):
            line = line.split("#", 1)[0].strip()
            if "=" not in line:
                continue
            key, value = (t.strip() for t in line.split("=", 1))
            if key == "order":
                order = int(value)
            elif key not in ("placement", "compare", "compare_split", "compare_side", "debug", "history"):
                lines.append("%s = %s" % (key, value))
        found.append((order, os.path.basename(path)[:-5], "; ".join(lines)))
    pts = [("frame", "enabled = 1; network = off; debug = identity")]
    pts += [("preset-" + p, "preset = " + p) for p in ("light", "moderate", "reference", "overdrive", "remix")]
    return pts + [(name, lines) for _, name, lines in sorted(found)]


def load(path, w, h):
    a = np.fromfile(path, dtype=np.float16)
    if a.size != w * h * 4:
        raise SystemExit("%s: %d values, expected %d (%dx%d RGBA halves)" % (path, a.size, w * h * 4, w, h))
    return np.nan_to_num(a.astype(np.float32).reshape(h, w, 4)[:, :, :3], nan=0.0, posinf=64.0, neginf=0.0).clip(0.0, 64.0)


def proxy255(scene):
    """the display proxy of nr_frame.glsl with paper white 1, as 0..255"""
    v = np.where(scene > 0.75, 0.75 + 0.25 * (1.0 - np.exp(-5.770780 * (scene - 0.75))), scene)
    v = np.clip(v, 0.0, 1.0)
    return 255.0 * np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.power(np.maximum(v, 1e-9), 1.0 / 2.4) - 0.055)


def gaussian(img, sigma):
    r = int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2).astype(np.float32)
    k /= k.sum()
    pad = np.pad(img, ((r, r), (0, 0), (0, 0)), mode="edge")
    out = sum(k[j] * pad[j:j + img.shape[0]] for j in range(2 * r + 1))
    pad = np.pad(out, ((0, 0), (r, r), (0, 0)), mode="edge")
    return sum(k[j] * pad[:, j:j + img.shape[1]] for j in range(2 * r + 1))


def oklab(c255):
    c = c255 / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                   [0.0883024619, 0.2817188376, 0.6299787005]], dtype=np.float32)
    m2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                   [0.0259040371, 0.7827717662, -0.8086757660]], dtype=np.float32)
    return np.cbrt(lin @ m1.T) @ m2.T


def zones(ref255):
    y = ref255 @ LUMA
    lo, hi = np.percentile(y, [25, 75])
    return y <= lo, (y > lo) & (y < hi), y >= hi


def numbers(img255, ref255, z, sigma=6.0):
    y = img255 @ LUMA
    lab = oklab(img255)
    delta = img255 - ref255
    low = gaussian(delta, sigma)
    return {"mae": float(np.abs(delta).mean()), "low": float(np.sqrt((low ** 2).mean())), "high": float(np.sqrt(((delta - low) ** 2).mean())),
            "shadow": float(y[z[0]].mean()), "mid": float(y[z[1]].mean()), "highlight": float(y[z[2]].mean()),
            "chroma": float(np.hypot(lab[..., 1], lab[..., 2]).mean() * 100.0), "warm": float(lab[..., 2].mean() * 100.0),
            "r-b": float((img255[..., 0] - img255[..., 2]).mean())}


COLUMNS = ["mae", "low", "high", "shadow", "mid", "highlight", "chroma", "warm", "r-b"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("layer")
    ap.add_argument("frame")
    ap.add_argument("out")
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--gpu", default="")
    ap.add_argument("--points")
    ap.add_argument("--profiles")
    ap.add_argument("--only", default="")
    ap.add_argument("--raw", action="store_true", help="keep each result's RGBA16F file too (17 MB each at 1080p)")
    ap.add_argument("--frames", type=int, default=34)
    a = ap.parse_args()
    w, h = (int(v) for v in a.size.lower().split("x"))
    show = proxy255
    os.makedirs(a.out, exist_ok=True)
    tmp = os.path.join(a.out, "tmp")
    os.makedirs(tmp, exist_ok=True)
    frame = load(a.frame, w, h)
    ref = show(frame)
    z = zones(ref)
    pts = read_points(a.points) if a.points else read_profiles(a.profiles) if a.profiles else builtin_points()
    only = [n for n in a.only.split(",") if n]
    if only:
        pts = [p for p in pts if p[0] in only]
    rows = []
    done = {}
    table = os.path.join(a.out, "scan.csv")
    if os.path.exists(table):   # a scan goes on where it stopped
        for r in csv.DictReader(open(table, encoding="utf-8")):
            done[r["name"]] = r
    for name, settings in pts:
        if name in done and done[name]["settings"] == settings and os.path.exists(os.path.join(a.out, name + ".png")):
            rows.append(done[name])
            continue
        lines = ["compare = off", "history = 0"] + [s.strip() for s in settings.split(";") if s.strip()]
        env = dict(os.environ, TMPDIR=tmp, HOLD_TEST_NETWORK="1", HOLD_TEST_PLACEMENT="before", HOLD_TEST_KEEP="1", HOLD_TEST_DUMP_AT="2",
                   HOLD_TEST_SETTINGS="\\n".join(lines))
        cmd = [os.path.join(HERE, "..", "tests", "run_hold_test.sh"), a.layer, "--", "--network", "--size", "%dx%d" % (w, h), "--image", a.frame,
               "--frames", str(a.frames), "--expect", "before"]
        if a.gpu:
            cmd += ["--gpu", a.gpu]
        run = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        kept = [l.split("kept: ", 1)[1].strip() for l in run.stdout.splitlines() if l.startswith("kept: ")]
        outs = sorted(glob.glob(os.path.join(kept[0], "neural-*-before-*-out.rgba16f"))) if kept else []
        if not outs:
            sys.stderr.write("%s: no dump (the network did not run?)\n%s\n" % (name, "\n".join(run.stdout.splitlines()[-6:])))
            if kept:
                shutil.rmtree(kept[0], ignore_errors=True)
            continue
        result = load(outs[0], w, h)
        ms = ""
        for l in run.stdout.splitlines():
            if "the network ran in" in l and "mean" in l:
                ms = l.split("mean", 1)[1].split("ms", 1)[0].strip()
        if a.raw:
            shutil.copyfile(outs[0], os.path.join(a.out, name + ".rgba16f"))
        shutil.rmtree(kept[0], ignore_errors=True)
        img = show(result)
        Image.fromarray((img.clip(0, 255) + 0.5).astype(np.uint8), "RGB").save(os.path.join(a.out, name + ".png"))
        n = numbers(img, ref, z)
        row = {"name": name, "settings": settings, "network_ms": ms}
        row.update({k: "%.3f" % n[k] for k in COLUMNS})
        rows.append(row)
        print("%-34s %s" % (name, "  ".join("%s %7.2f" % (k, n[k]) for k in COLUMNS)), flush=True)
        with open(table, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=["name", "settings", "network_ms"] + COLUMNS)
            wr.writeheader()
            wr.writerows(rows)
    with open(os.path.join(a.out, "scan.md"), "w", encoding="utf-8") as f:
        f.write("| point | settings | " + " | ".join(COLUMNS) + " |\n|---|---|" + "---:|" * len(COLUMNS) + "\n")
        for r in rows:
            f.write("| %s | `%s` | %s |\n" % (r["name"], r["settings"], " | ".join("%.2f" % float(r[k]) for k in COLUMNS)))
    try:
        os.rmdir(tmp)
    except OSError:
        pass
    print("scan: %d points in %s (scan.csv, scan.md, one PNG each)" % (len(rows), a.out))


if __name__ == "__main__":
    main()
