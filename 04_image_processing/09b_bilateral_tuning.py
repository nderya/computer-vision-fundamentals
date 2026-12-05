"""Konu 4.3 - Bilateral filtrede sigmaColor ayarı: gürültü ile kenar arasındaki denge."""
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

IMAGES = Path(__file__).resolve().parent.parent / "images"

# 1) SAHNE: 08 ve 09 ile birebir aynı
rng = np.random.default_rng(0)
H, W = 200, 400
y, x = np.mgrid[0:H, 0:W]
clean = np.full((H, W), 0.25)
for cx, cy, r, b in [(60, 70, 30, 0.9), (300, 60, 22, 0.5), (200, 150, 25, 0.9)]:
    clean[(x - cx) ** 2 + (y - cy) ** 2 < r**2] = b
for top, bottom, left, right, b in [(40, 90, 150, 230, 0.7), (120, 170, 40, 110, 0.5), (125, 175, 290, 370, 0.7)]:
    clean[top:bottom, left:right] = b
noisy = clean + rng.normal(0, 0.12, clean.shape)


# 2) 09'daki ölçümlerin aynısı
def background_noise(img):
    return img[5:30, 5:395].std()


def edge_width(img):
    profile = img[130:160, 25:60].mean(axis=0)
    return int(np.sum((profile > 0.30) & (profile < 0.45)))


def bilateral(sigma_color):
    """Sadece sigmaColor değişiyor; d ve sigmaSpace 09'daki gibi sabit."""
    return cv2.bilateralFilter(noisy.astype(np.float32), d=9, sigmaColor=sigma_color, sigmaSpace=3)


# 3) BİRÇOK AYARI DENE ve ölç
sigmas = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 1.0]
noises, widths = [], []
print(f"{'sigmaColor':>10}{'Background noise':>18}{'Edge width':>14}")
for s in sigmas:
    img = bilateral(s)
    noises.append(background_noise(img))
    widths.append(edge_width(img))
    print(f"{s:>10}{noises[-1]:>18.3f}{widths[-1]:>11} px")

# 4) ÇİZİM
fig, ax = plt.subplot_mosaic([["b0", "b1", "b2", "b3"],
                              ["noise", "noise", "edge", "edge"]], figsize=(16, 8))

# Üst satır: 4 örnek ayarın görüntüsü
for i, s in enumerate([0.05, 0.15, 0.3, 0.6]):
    img = bilateral(s)
    ax[f"b{i}"].imshow(img, cmap="gray", vmin=0, vmax=1)
    ax[f"b{i}"].set_title(f"sigmaColor = {s}\nnoise {background_noise(img):.3f}, edge {edge_width(img)} px")
    ax[f"b{i}"].axis("off")

# Alt satır: ayar değiştikçe iki ölçüm nasıl değişiyor?
# Kesikli çizgiler: 09'daki ortalama ve medyan filtresinin değerleri (karşılaştırma için)
ax["noise"].plot(sigmas, noises, "bo-")
ax["noise"].axhline(0.018, color="gray", linestyle="--", label="mean 7x7 (script 09)")
ax["noise"].axhline(0.022, color="green", linestyle="--", label="median 7x7 (script 09)")
ax["noise"].set_xlabel("sigmaColor")
ax["noise"].set_ylabel("Background noise (lower = better)")
ax["noise"].legend()
ax["noise"].grid(True, alpha=0.3)

ax["edge"].plot(sigmas, widths, "ro-")
ax["edge"].axhline(5, color="gray", linestyle="--", label="mean 7x7 (script 09)")
ax["edge"].axhline(3, color="green", linestyle="--", label="median 7x7 (script 09)")
ax["edge"].set_xlabel("sigmaColor")
ax["edge"].set_ylabel("Edge width, px (lower = better)")
ax["edge"].legend()
ax["edge"].grid(True, alpha=0.3)

plt.suptitle("Bilateral filter: how does sigmaColor trade noise against edge sharpness?")
plt.tight_layout()
IMAGES.mkdir(exist_ok=True)
plt.savefig(IMAGES / "09b_bilateral_tuning.png", dpi=150)
plt.show()
