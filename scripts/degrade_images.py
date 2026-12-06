"""Create degraded copies of the manifest images (for the degradation ablation).

Conditions:
  blur   : Gaussian blur, radius 4
  lowres : downscale to 1/8 size, then upscale back (bicubic)
Output: data/degraded/<condition>/<image>.jpg
"""
import os
from PIL import Image, ImageFilter

SRC = "data/raw/images"
CONDITIONS = {
    "blur": lambda im: im.filter(ImageFilter.GaussianBlur(radius=4)),
    "lowres": lambda im: im.resize((max(1, im.width // 8), max(1, im.height // 8)),
                                   Image.BICUBIC).resize(im.size, Image.BICUBIC),
}

names = [n for n in sorted(os.listdir(SRC)) if n.lower().endswith(".jpg")]
for cond, fn in CONDITIONS.items():
    out = os.path.join("data/degraded", cond)
    os.makedirs(out, exist_ok=True)
    for n in names:
        fn(Image.open(os.path.join(SRC, n)).convert("RGB")).save(os.path.join(out, n), quality=95)
    print(cond, len(names), "images ->", out)