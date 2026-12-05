"""Konu 1.3 - İnce mercek: odaklanma ve alan derinliği."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

IMAGES = Path(__file__).resolve().parent.parent / "images"

# Tüm uzunluklar milimetre (mm)
f = 50.0  # merceğin odak uzaklığı: 50 mm


def image_distance(u, f):
    """İnce mercek denklemi 1/f = 1/u + 1/v  ->  v = 1 / (1/f - 1/u)"""
    return 1.0 / (1.0 / f - 1.0 / u)


# 1) TABLO: nesne uzaklaştıkça net görüntü nerede oluşuyor?
print("Object distance u   ->   In-focus image distance v")
for u in [500, 1000, 2000, 10000, 100000]:
    print(f"{u / 1000:8.1f} m         ->   {image_distance(u, f):.2f} mm")

# 2) GRAFİK: sensör 2 m'ye odaklanmış. Diğer uzaklıklar ne kadar bulanık?
u_focus = 2000.0
v_sensor = image_distance(u_focus, f)  # sensörün durduğu yer

u = np.linspace(500, 20000, 1000)  # 0.5 m ile 20 m arası nesneler
v = image_distance(u, f)           # her nesnenin net görüntüsünün oluşacağı yer

# Diyafram açıklığı A = f / N  (N: f-sayısı, örn. f/2, f/8)
for N in [2, 8]:
    A = f / N
    # Benzer üçgenler: ışık konisi A çapında başlar, v'de noktaya iner.
    # Sensör v_sensor'da olduğu için orada koninin çapı:
    blur = A * np.abs(v - v_sensor) / v
    plt.plot(u / 1000, blur, label=f"f/{N} (aperture diameter {A:.1f} mm)")

plt.axhline(0.03, color="gray", linestyle="--", label="acceptable sharpness limit (0.03 mm)")
plt.axvline(u_focus / 1000, color="red", linestyle=":", label="focus distance (2 m)")
plt.xscale("log")
plt.ylim(0, 0.6)
plt.xlabel("Object distance (m)")
plt.ylabel("Blur circle diameter on sensor (mm)")
plt.title("50 mm lens focused at 2 m: depth of field")
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()
IMAGES.mkdir(exist_ok=True)
plt.savefig(IMAGES / "03_thin_lens_focus.png", dpi=150)
plt.show()
