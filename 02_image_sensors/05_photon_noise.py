"""Konu 2.3 - Foton gürültüsü ve çoklu kare ortalaması (gece modu)."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

IMAGES = Path(__file__).resolve().parent.parent / "images"

rng = np.random.default_rng(0)  # rastgele sayı üreteci (0: her çalıştırmada aynı sonuç)

# 1) SADE SAHNE: koyu arka plan üzerinde 3 farklı parlaklıkta daire (0-1 arası)
N = 256
y, x = np.mgrid[0:N, 0:N]
scene = np.full((N, N), 0.2)  # arka plan: koyu gri
for center_x, brightness in [(50, 0.4), (128, 0.7), (206, 1.0)]:
    disk = (x - center_x) ** 2 + (y - 128) ** 2 < 35**2
    scene[disk] = brightness


def capture(scene, photons):
    """Bir kare çek: her piksele ortalama (parlaklık x foton) kadar foton düşer,
    ama gerçek sayı rastgeledir (Poisson dağılımı). Sonra 0-1 aralığına geri ölçekle."""
    counted = rng.poisson(scene * photons)
    return counted / photons


def night_mode(scene, photons, n_frames):
    """Aynı sahneden birden fazla kare çekip ortalamasını al."""
    frames = [capture(scene, photons) for _ in range(n_frames)]
    return np.mean(frames, axis=0)


fig, axes = plt.subplots(2, 3, figsize=(12, 8))

# Üst satır: ışık azalıyor
for ax, photons in zip(axes[0], [1000, 50, 5]):
    ax.imshow(capture(scene, photons), cmap="gray", vmin=0, vmax=1)
    ax.set_title(f"~{photons} photons per pixel")
    ax.axis("off")

# Alt satır: en karanlık durum (5 foton), ama birden fazla kare ortalaması
for ax, k in zip(axes[1], [1, 4, 16]):
    ax.imshow(night_mode(scene, 5, k), cmap="gray", vmin=0, vmax=1)
    ax.set_title(f"5 photons, average of {k} frame(s)")
    ax.axis("off")

plt.suptitle("Photon noise: less light = more grain (top); frame averaging = night mode (bottom)")
plt.tight_layout()
IMAGES.mkdir(exist_ok=True)
plt.savefig(IMAGES / "05_photon_noise.png", dpi=150)
plt.show()
