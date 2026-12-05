"""Konu 3.2 - Bağlı bileşen etiketleme ile parça sayma ve boyut filtresi."""
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

IMAGES = Path(__file__).resolve().parent.parent / "images"

# 1) SAHNE: 06 dosyasındakiyle birebir aynı (aynı rastgele sayılar dahil)
rng = np.random.default_rng(0)
H, W = 200, 400
y, x = np.mgrid[0:H, 0:W]
scene = np.full((H, W), 0.25)
for cx, cy, r, b in [(60, 70, 30, 0.9), (300, 60, 22, 0.5), (200, 150, 25, 0.9)]:
    scene[(x - cx) ** 2 + (y - cy) ** 2 < r**2] = b
for top, bottom, left, right, b in [(40, 90, 150, 230, 0.7), (120, 170, 40, 110, 0.5), (125, 175, 290, 370, 0.7)]:
    scene[top:bottom, left:right] = b
scene = scene + rng.normal(0, 0.04, scene.shape)

color_rng = np.random.default_rng(1)  # sadece boyama renkleri için


def count_parts(threshold, min_area=0):
    """Eşikle, birbirine değen beyaz pikselleri grupla, küçük grupları at."""
    binary = (scene > threshold).astype(np.uint8)  # OpenCV 0/1 tamsayı ister

    # Bağlı bileşen etiketleme: her gruba bir numara verir (0 = zemin)
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary)

    parts = []
    colored = np.zeros((H, W, 3))
    for label in range(1, n_labels):  # 0 zemin olduğu için 1'den başla
        area = stats[label, cv2.CC_STAT_AREA]
        if area < min_area:
            continue  # çok küçük: gürültü say, atla
        colored[labels == label] = color_rng.uniform(0.3, 1, 3)
        parts.append((centroids[label], area))
    return colored, parts


trials = [(0.40, 0, "Threshold 0.40"),
          (0.30, 0, "Threshold 0.30"),
          (0.30, 50, "Threshold 0.30 + drop parts < 50 px")]

fig, axes = plt.subplots(1, 3, figsize=(16, 4))

for ax, (threshold, min_area, title) in zip(axes, trials):
    colored, parts = count_parts(threshold, min_area)
    print(f"{title}: {len(parts)} parts found")
    ax.imshow(colored)
    ax.set_title(f"{title}\n{len(parts)} parts")
    ax.axis("off")
    if len(parts) <= 20:  # az parça varsa alanlarını üzerine yaz
        for (cx, cy), area in parts:
            print(f"    center ({cx:5.1f}, {cy:5.1f})  area {area} px")
            ax.text(cx, cy, str(area), color="black", ha="center", va="center", fontsize=9)

plt.tight_layout()
IMAGES.mkdir(exist_ok=True)
plt.savefig(IMAGES / "07_part_counting.png", dpi=150)
plt.show()
