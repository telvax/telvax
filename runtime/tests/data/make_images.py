"""Generate the tiny image fixtures for runtime/tests/image.rs.\n\nRun with the venv that has Pillow and NumPy: python runtime/tests/data/make_images.py\n"""
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

here = Path(__file__).resolve().parent

# A 4x3 RGB image: every pixel a distinct colour so channel order is visible.
rgb = np.array([
    [[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255]],
    [[0, 0, 0], [128, 64, 32], [10, 20, 30], [200, 100, 50]],
    [[1, 2, 3], [250, 240, 230], [17, 51, 85], [99, 101, 103]],
], dtype=np.uint8)
Image.fromarray(rgb, "RGB").save(here / "rgb.png")
Image.fromarray(rgb, "RGB").save(here / "rgb.jpg", quality=100, subsampling=0)

# PNG with alpha: the alpha channel must be dropped, RGB kept.
rgba = np.dstack([rgb, np.full((3, 4), 90, dtype=np.uint8)])
Image.fromarray(rgba, "RGBA").save(here / "rgba.png")

# JPEG with EXIF orientation 6 (rotate 90 CW): stored 3x2, displayed 2x3.
small = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
                  [[255, 255, 255], [0, 0, 0], [12, 34, 56]]], dtype=np.uint8)
exif = Image.Exif()
exif[274] = 6  # Orientation: rotate 90 CW
Image.fromarray(small, "RGB").save(here / "exif_rotated.jpg", exif=exif, quality=100, subsampling=0)

print("PNG values (0..1):")
print(np.array2string(rgb.astype(np.float64) / 255.0, precision=9, separator=", "))
print("JPEG values (Pillow decode, 0..1):")
j = np.asarray(Image.open(here / "rgb.jpg").convert("RGB"), dtype=np.float64) / 255.0
print(np.array2string(j, precision=9, separator=", "))
print("RGBA values (0..1):")
print(np.array2string(rgb.astype(np.float64) / 255.0, precision=9, separator=", "))
print("EXIF transposed shape:", ImageOps.exif_transpose(Image.open(here / "exif_rotated.jpg")).size)
print("EXIF transposed values:")
e = np.asarray(ImageOps.exif_transpose(Image.open(here / "exif_rotated.jpg")).convert("RGB"), dtype=np.float64) / 255.0
print(np.array2string(e, precision=9, separator=", "))

# Resize reference: bilinear with centre alignment and edge clamping.
def bilinear(a, width, height):
    h, w, _ = a.shape
    out = np.empty((height, width, 3), dtype=np.float64)
    for y in range(height):
        fy = min(max((y + 0.5) * h / height - 0.5, 0.0), h - 1)
        y0 = int(np.floor(fy)); y1 = min(y0 + 1, h - 1); fy -= y0
        for x in range(width):
            fx = min(max((x + 0.5) * w / width - 0.5, 0.0), w - 1)
            x0 = int(np.floor(fx)); x1 = min(x0 + 1, w - 1); fx -= x0
            out[y, x] = ((1 - fx) * (1 - fy) * a[y0, x0] + fx * (1 - fy) * a[y0, x1]
                         + (1 - fx) * fy * a[y1, x0] + fx * fy * a[y1, x1])
    return out

src = rgb.astype(np.float64) / 255.0
r = bilinear(src, 6, 5)
print("RESIZE 6x5:")
print(np.array2string(r, precision=9, separator=", "))
mean = np.array([0.1, 0.2, 0.3]); std = np.array([0.5, 0.25, 2.0])
n = (src - mean) / std
print("NORMALIZE:")
print(np.array2string(n, precision=9, separator=", "))
