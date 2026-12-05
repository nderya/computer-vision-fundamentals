"""Konu 2.1 - Görüntü sensörü: örnekleme (piksel sayısı) ve nicemleme (bit derinliği)."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

IMAGES = Path(__file__).resolve().parent.parent / "images"


def scene(x, y):
    """Merceğin oluşturduğu 'sürekli' görüntü: her (x, y) noktası için 0-1 arası parlaklık.
    - Dışa doğru sıklaşan halkalar: ince detay
    - Soldan sağa yumuşak parlaklık geçişi
    """
    r2 = x**2 + y**2
    rings = np.sin(60 * r2)
    gradient = x  # -1 (sol) ile +1 (sağ) arası
    return 0.5 + 0.25 * rings + 0.25 * gradient


def sample(N):
    """Sahneyi N x N pikselle örnekle: her pikselin merkezindeki değeri oku."""
    coords = np.linspace(-1, 1, N)
    X, Y = np.meshgrid(coords, coords)
    return scene(X, Y)


def quantize(image, bits):
    """Parlaklığı 2^bit seviyeye yuvarla. Örn. 3 bit -> 8 seviye."""
    levels = 2**bits
    return np.round(image * (levels - 1)) / (levels - 1)


fig, axes = plt.subplots(2, 3, figsize=(12, 8))

# Üst satır: ÖRNEKLEME - piksel sayısı azalıyor
for ax, N in zip(axes[0], [256, 64, 16]):
    ax.imshow(sample(N), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax.set_title(f"{N} x {N} pixels")
    ax.axis("off")

# Alt satır: NİCEMLEME - piksel sayısı sabit (256), bit derinliği azalıyor
high_res = sample(256)
for ax, bits in zip(axes[1], [8, 3, 1]):
    ax.imshow(quantize(high_res, bits), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax.set_title(f"{bits} bit = {2**bits} levels")
    ax.axis("off")

plt.suptitle("Image sensor: sampling (top) and quantization (bottom)")
plt.tight_layout()
IMAGES.mkdir(exist_ok=True)
plt.savefig(IMAGES / "04_sampling_quantization.png", dpi=150)
plt.show()
