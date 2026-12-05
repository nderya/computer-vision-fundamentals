"""Konu 3.1 - Eşikleme ve histogram: gri görüntüden ikili (siyah-beyaz) görüntüye."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

IMAGES = Path(__file__).resolve().parent.parent / "images"

rng = np.random.default_rng(0)

# 1) SAHNE: koyu bir bant üzerinde 6 parça (yükseklik 200, genişlik 400 piksel)
H, W = 200, 400
y, x = np.mgrid[0:H, 0:W]
scene = np.full((H, W), 0.25)  # bant: koyu gri

# Daireler: (merkez x, merkez y, yarıçap, parlaklık)
for cx, cy, r, b in [(60, 70, 30, 0.9), (300, 60, 22, 0.5), (200, 150, 25, 0.9)]:
    scene[(x - cx) ** 2 + (y - cy) ** 2 < r**2] = b

# Dikdörtgenler: (üst, alt, sol, sağ, parlaklık)
for top, bottom, left, right, b in [(40, 90, 150, 230, 0.7), (120, 170, 40, 110, 0.5), (125, 175, 290, 370, 0.7)]:
    scene[top:bottom, left:right] = b

# Biraz gürültü ekle (Konu 2'de gördüğümüz karıncalanma)
scene = scene + rng.normal(0, 0.04, scene.shape)

# 2) EŞİKLEME: eşikten parlak -> beyaz (nesne), değilse -> siyah (zemin)
thresholds = [(0.30, "too low", "red"), (0.40, "good", "green"), (0.70, "too high", "orange")]

fig, ax = plt.subplot_mosaic([["scene", "hist", "hist"],
                              ["t0", "t1", "t2"]], figsize=(14, 7))

ax["scene"].imshow(scene, cmap="gray", vmin=0, vmax=1)
ax["scene"].set_title("Camera image")
ax["scene"].axis("off")

# Histogram: her parlaklık değerinden kaç piksel var?
ax["hist"].hist(scene.ravel(), bins=100, range=(0, 1.1), color="gray")
ax["hist"].set_yscale("log")  # zemin çok baskın; küçük tepeler görünsün diye log ölçek
ax["hist"].set_xlabel("Brightness")
ax["hist"].set_ylabel("Pixel count (log)")
ax["hist"].set_title("Histogram")

for i, (t, name, color) in enumerate(thresholds):
    ax["hist"].axvline(t, color=color, linewidth=2, label=f"threshold {t} ({name})")
    binary = scene > t  # True/False dizisi: ikili görüntü
    ax[f"t{i}"].imshow(binary, cmap="gray")
    ax[f"t{i}"].set_title(f"Threshold {t}: {name}", color=color)
    ax[f"t{i}"].axis("off")

ax["hist"].legend()
plt.tight_layout()
IMAGES.mkdir(exist_ok=True)
plt.savefig(IMAGES / "06_thresholding.png", dpi=150)
plt.show()
