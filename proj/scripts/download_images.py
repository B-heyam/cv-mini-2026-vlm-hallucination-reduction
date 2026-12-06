"""Download the COCO val2014 images listed in data/manifest/images_needed.txt."""
import os, urllib.request

BASE = "http://images.cocodataset.org/val2014/"
OUT = "data/raw/images"
os.makedirs(OUT, exist_ok=True)

names = [l.strip() for l in open("data/manifest/images_needed.txt") if l.strip()]
for i, n in enumerate(names, 1):
    path = os.path.join(OUT, n)
    if os.path.exists(path):
        continue
    urllib.request.urlretrieve(BASE + n, path)
    print(f"{i}/{len(names)} {n}")
print("done:", len(os.listdir(OUT)), "images")
