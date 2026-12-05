"""Konu 4.2 - Kenar koruyan filtreler: ortalama, medyan ve bilateral karşılaştırması."""
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

IMAGES = Path(__file__).resolve().parent.parent / "images"

# 1) SAHNE: 08 ile birebir aynı (aynı gürültü dahil)
rng = np.random.default_rng(0)
H, W = 200, 400
y, x = np.mgrid[0:H, 0:W]
clean = np.full((H, W), 0.25)
for cx, cy, r, b in [(60, 70, 30, 0.9), (300, 60, 22, 0.5), (200, 150, 25, 0.9)]:
    clean[(x - cx) ** 2 + (y - cy) ** 2 < r**2] = b
for top, bottom, left, right, b in [(40, 90, 150, 230, 0.7), (120, 170, 40, 110, 0.5), (125, 175, 290, 370, 0.7)]:
    clean[top:bottom, left:right] = b
noisy = clean + rng.normal(0, 0.12, clean.shape)

# 2) ÜÇ FİLTRE
mean = cv2.blur(noisy, (7, 7))

# Medyan: OpenCV büyük pencerede 0-255 tamsayı istiyor -> 8 bit'e çevir, filtrele, geri çevir
noisy_8bit = np.clip(noisy * 255, 0, 255).astype(np.uint8)
median = cv2.medianBlur(noisy_8bit, 7) / 255.0

# Bilateral: d = komşuluk çapı, sigmaColor = "ne kadar benzer parlaklık komşu sayılır",
#            sigmaSpace = "ne kadar uzaktaki piksel hesaba katılır"
bilateral = cv2.bilateralFilter(noisy.astype(np.float32), d=9, sigmaColor=0.15, sigmaSpace=3)

trials = [("Mean 7x7", mean), ("Median 7x7", median), ("Bilateral", bilateral)]


# 3) ÖLÇÜMLER: gözle bakmanın yanında sayıyla da karşılaştıralım
def background_noise(img):
    """Hiç parça olmayan üst şeritte parlaklığın ne kadar dalgalandığı (küçük = temiz)."""
    return img[5:30, 5:395].std()


def edge_width(img):
    """Sönük dikdörtgenin sol kenarında (x = 40) geçişin kaç piksel sürdüğü (küçük = keskin).
    30 satırın ortalamasını alıyoruz ki gürültü ölçümü bozmasın."""
    profile = img[130:160, 25:60].mean(axis=0)
    return int(np.sum((profile > 0.30) & (profile < 0.45)))


print(f"{'Filter':<14}{'Background noise':>18}{'Edge width':>14}")
print(f"{'No filter':<14}{background_noise(noisy):>18.3f}{edge_width(noisy):>11} px")
for name, img in trials:
    print(f"{name:<14}{background_noise(img):>18.3f}{edge_width(img):>11} px")

# 4) ÇİZİM: üstte görüntüler, altta y = 150 kesiti
PROFILE_ROW = 150
fig, axes = plt.subplots(2, 3, figsize=(15, 7))

for col, (name, img) in enumerate(trials):
    top = axes[0, col]
    top.imshow(img, cmap="gray", vmin=0, vmax=1)
    top.axhline(PROFILE_ROW, color="red", linewidth=1)
    top.set_title(f"{name}\nnoise {background_noise(img):.3f}, edge {edge_width(img)} px")
    top.axis("off")

    bottom = axes[1, col]
    bottom.plot(clean[PROFILE_ROW], "k--", linewidth=1, label="ideal")
    bottom.plot(img[PROFILE_ROW], "b-", linewidth=1, label="filtered")
    bottom.set_ylim(-0.1, 1.3)
    bottom.set_xlabel("x (pixel)")
    bottom.grid(True, alpha=0.3)

axes[1, 0].set_ylabel("Brightness")
axes[1, 0].legend(loc="upper left")
plt.suptitle("Mean, median and bilateral: which one removes noise while keeping edges?")
plt.tight_layout()
IMAGES.mkdir(exist_ok=True)
plt.savefig(IMAGES / "09_edge_preserving_filters.png", dpi=150)
plt.show()
