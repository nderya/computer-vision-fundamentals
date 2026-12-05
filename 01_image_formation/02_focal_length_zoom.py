"""Konu 1.2 - Odak uzaklığı: zoom ve perspektif (dolly zoom)."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

IMAGES = Path(__file__).resolve().parent.parent / "images"

# 01'deki küp ve kenarlar (aynı)
cube = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
edges = [(i, j) for i in range(8) for j in range(i + 1, 8)
         if np.sum(cube[i] != cube[j]) == 1]


def project(points, f):
    """İğne deliği modeli: x = f*X/Z, y = f*Y/Z"""
    X, Y, Z = points[:, 0], points[:, 1], points[:, 2]
    return np.stack([f * X / Z, f * Y / Z], axis=1)


def draw(ax, f, Z0):
    p2 = project(cube + np.array([0.5, 0.5, Z0]), f)
    for i, j in edges:
        ax.plot([p2[i, 0], p2[j, 0]], [p2[i, 1], p2[j, 1]], "b-")
    ax.set_title(f"f = {f}, Z = {Z0}")
    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(-0.5, 0.5)
    ax.set_aspect("equal")
    ax.grid(True)


fig, axes = plt.subplots(2, 3, figsize=(12, 8))

# Üst satır: küp hep aynı yerde (Z = 10), sadece f değişiyor -> ZOOM
for ax, f in zip(axes[0], [0.5, 1, 2]):
    draw(ax, f, 10)

# Alt satır: f ve Z birlikte büyüyor (f/Z sabit) -> küp aynı boyutta kalır,
# ama perspektif değişir (ön ve arka yüz arasındaki fark)
for ax, (f, Z0) in zip(axes[1], [(0.5, 5), (1, 10), (2, 20)]):
    draw(ax, f, Z0)

axes[0, 0].set_ylabel("Top: only f changes")
axes[1, 0].set_ylabel("Bottom: f/Z constant")
plt.suptitle("Focal length: zoom (top) and dolly zoom (bottom)")
plt.tight_layout()
IMAGES.mkdir(exist_ok=True)
plt.savefig(IMAGES / "02_focal_length_zoom.png", dpi=150)
plt.show()
