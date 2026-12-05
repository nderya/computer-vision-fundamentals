"""Konu 4.1 - Ortalama filtresi: gürültü azalır ama kenarlar yumuşar."""
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

IMAGES = Path(__file__).resolve().parent.parent / "images"

# 1) SAHNE: 06'daki parçalar, bu kez daha fazla gürültüyle
rng = np.random.default_rng(0)
H, W = 200, 400
y, x = np.mgrid[0:H, 0:W]
clean = np.full((H, W), 0.25)
for cx, cy, r, b in [(60, 70, 30, 0.9), (300, 60, 22, 0.5), (200, 150, 25, 0.9)]:
    clean[(x - cx) ** 2 + (y - cy) ** 2 < r**2] = b
for top, bottom, left, right, b in [(40, 90, 150, 230, 0.7), (120, 170, 40, 110, 0.5), (125, 175, 290, 370, 0.7)]:
    clean[top:bottom, left:right] = b
noisy = clean + rng.normal(0, 0.12, clean.shape)  # 06'dakinin 3 katı gürültü

# 2) ORTALAMA FİLTRESİ: her piksel = k x k komşuluğunun ortalaması
trials = [("Noisy (no filter)", noisy)]
for k in [3, 7, 15]:
    trials.append((f"Mean {k}x{k}", cv2.blur(noisy, (k, k))))

# 3) KESİT: y = 150 satırı boyunca parlaklık (3 parçanın içinden geçiyor)
PROFILE_ROW = 150

fig, axes = plt.subplots(2, 4, figsize=(18, 7))

for col, (title, image) in enumerate(trials):
    # Üst: görüntü + kesitin geçtiği yeri gösteren kırmızı çizgi
    top = axes[0, col]
    top.imshow(image, cmap="gray", vmin=0, vmax=1)
    top.axhline(PROFILE_ROW, color="red", linewidth=1)
    top.set_title(title)
    top.axis("off")

    # Alt: kırmızı çizgi boyunca parlaklık
    bottom = axes[1, col]
    bottom.plot(clean[PROFILE_ROW], "k--", linewidth=1, label="ideal (noise-free)")
    bottom.plot(image[PROFILE_ROW], "b-", linewidth=1, label="this image")
    bottom.set_ylim(-0.1, 1.3)
    bottom.set_xlabel("x (pixel)")
    bottom.grid(True, alpha=0.3)

axes[1, 0].set_ylabel("Brightness")
axes[1, 0].legend(loc="upper left")
plt.suptitle("Mean filter: noise drops but edges soften")
plt.tight_layout()
IMAGES.mkdir(exist_ok=True)
plt.savefig(IMAGES / "08_mean_filter.png", dpi=150)
plt.show()
