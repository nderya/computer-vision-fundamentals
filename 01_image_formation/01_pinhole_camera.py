"""Konu 1.1 - İğne deliği kamera: 3B noktaların 2B görüntüye yansıtılması."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

IMAGES = Path(__file__).resolve().parent.parent / "images"

# 1) Küpün 8 köşesi (dünya koordinatları). Küp merkezde, kenarı 2 birim.
cube = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)

# 2) Köşeleri birbirine bağlayan 12 kenar (sadece bir koordinatı farklı olan köşe çiftleri)
edges = [(i, j) for i in range(8) for j in range(i + 1, 8)
         if np.sum(cube[i] != cube[j]) == 1]

f = 1.0  # odak uzaklığı


def project(points, f):
    """İğne deliği modeli: x = f*X/Z, y = f*Y/Z"""
    X, Y, Z = points[:, 0], points[:, 1], points[:, 2]
    return np.stack([f * X / Z, f * Y / Z], axis=1)


# 3) Küpü kameradan farklı uzaklıklara koyup yansıt
distances = [5, 10, 20]
fig, axes = plt.subplots(1, 3, figsize=(12, 4))

for ax, Z0 in zip(axes, distances):
    moved = cube + np.array([0.5, 0.5, Z0])  # küpü biraz yana ve Z0 kadar ileri taşı
    p2 = project(moved, f)
    for i, j in edges:
        ax.plot([p2[i, 0], p2[j, 0]], [p2[i, 1], p2[j, 1]], "b-")
    ax.set_title(f"Z = {Z0}")
    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(-0.5, 0.5)
    ax.set_aspect("equal")
    ax.grid(True)

plt.suptitle("Pinhole camera: the image shrinks as distance grows")
plt.tight_layout()
IMAGES.mkdir(exist_ok=True)
plt.savefig(IMAGES / "01_pinhole_camera.png", dpi=150)
plt.show()
