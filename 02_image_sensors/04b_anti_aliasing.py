"""Konu 2.2 - Örtüşme (aliasing) ve örneklemeden önce bulanıklaştırarak önlenmesi."""
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

IMAGES = Path(__file__).resolve().parent.parent / "images"


def scene(x, y):
    """04 dosyasındaki ile aynı sahne: halkalar + soldan sağa geçiş."""
    r2 = x**2 + y**2
    return 0.5 + 0.25 * np.sin(60 * r2) + 0.25 * x


# Sahneyi önce çok ince (1024 x 1024) bir ızgarada hesaplıyoruz.
# Bu, merceğin sensöre düşürdüğü "sürekli" görüntünün yerine geçiyor.
FINE = 1024
coords = np.linspace(-1, 1, FINE)
X, Y = np.meshgrid(coords, coords)
fine_image = scene(X, Y)


def sample_direct(N):
    """04'teki gibi: her pikselin merkezindeki tek noktayı oku."""
    step = FINE // N
    return fine_image[step // 2::step, step // 2::step]


def blur_then_sample(N):
    """Önce bir piksel boyutunda bulanıklaştır, sonra aynı noktaları oku."""
    step = FINE // N
    blurred = cv2.GaussianBlur(fine_image, (0, 0), sigmaX=step / 2)
    return blurred[step // 2::step, step // 2::step]


fig, axes = plt.subplots(2, 3, figsize=(12, 8))

for col, N in enumerate([256, 64, 16]):
    for row, (method, name) in enumerate([(sample_direct, "direct"),
                                          (blur_then_sample, "pre-blurred")]):
        ax = axes[row, col]
        ax.imshow(method(N), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(f"{N} x {N}, {name}")
        ax.axis("off")

plt.suptitle("Aliasing: false patterns (top) and prevention by blurring before sampling (bottom)")
plt.tight_layout()
IMAGES.mkdir(exist_ok=True)
plt.savefig(IMAGES / "04b_anti_aliasing.png", dpi=150)
plt.show()
