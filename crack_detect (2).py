"""Simple crack detection with OpenCV.

Usage:
    python crack_detect.py                 # makes a realistic concrete test image
    python crack_detect.py my_photo.jpg    # runs on your own image
"""
import sys
import cv2
import numpy as np
from skimage.filters import sato
from skimage.morphology import skeletonize, remove_small_objects


def make_test_image(path="concrete_cracked.png", size=(600, 800), seed=7):
    """Synthetic concrete: noise texture + stains + uneven light + random cracks."""
    rng = np.random.default_rng(seed)
    h, w = size
    base = np.full((h, w), 150, np.float32)
    for sigma, amp in [(40, 18), (10, 8), (3, 4), (1, 2.5)]:   # multi-scale texture
        n = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigma)
        base += n / n.std() * amp
    for _ in range(25):                                         # pits / pores
        cv2.circle(base, (int(rng.integers(w)), int(rng.integers(h))),
                   int(rng.integers(1, 4)), 90, -1)
    yy, xx = np.mgrid[0:h, 0:w]
    base *= 0.8 + 0.3 * (xx / w)                                # uneven lighting

    crack = np.zeros((h, w), np.uint8)
    for _ in range(3):                                          # jagged random-walk cracks
        x, y = int(rng.integers(w // 6, 5 * w // 6)), int(rng.integers(0, h // 6))
        ang = np.pi / 2 + rng.normal(0, 0.5)
        for _ in range(rng.integers(120, 200)):
            ang += rng.normal(0, 0.25)
            nx, ny = int(x + 3 * np.cos(ang)), int(y + 3 * np.sin(ang))
            cv2.line(crack, (x, y), (nx, ny), 255, int(rng.integers(1, 3)))
            if rng.random() < 0.02:                             # small branch
                bx, by, ba = nx, ny, ang + rng.choice([-1, 1]) * 0.8
                for _ in range(30):
                    ba += rng.normal(0, 0.3)
                    cv2.line(crack, (bx, by), (int(bx + 3*np.cos(ba)), int(by + 3*np.sin(ba))), 255, 1)
                    bx, by = int(bx + 3*np.cos(ba)), int(by + 3*np.sin(ba))
            x, y = nx, ny
            if not (0 <= x < w and 0 <= y < h):
                break
    crack = cv2.GaussianBlur(crack, (0, 0), 0.8)
    img = base - crack.astype(np.float32) * 0.6
    img = np.clip(img, 0, 255).astype(np.uint8)
    cv2.imwrite(path, img)
    return path


def detect_cracks(path):
    img = cv2.imread(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 1. Normalise lighting + boost local contrast
    gray = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    # 2. Ridge filter: highlights thin DARK lines (cracks) on a lighter surface
    ridge = sato(gray.astype(np.float32) / 255, sigmas=[1.5, 2.5, 3.5], black_ridges=True)
    ridge = (255 * ridge / ridge.max()).astype(np.uint8)

    # 3. Threshold + clean up small noise
    thr = max(np.percentile(ridge, 97), 0.35 * ridge.max())
    mask = ridge > thr
    mask = remove_small_objects(mask, max_size=149)

    # 4. Skeleton -> approximate crack length; distance transform -> width
    skel = skeletonize(mask)
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    widths = 2 * dist[skel]

    return img, mask, skel, widths


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else make_test_image()
    img, mask, skel, widths = detect_cracks(path)

    overlay = img.copy()
    overlay[mask] = (0, 0, 255)                                 # crack area in red
    overlay[cv2.dilate(skel.astype(np.uint8), np.ones((2, 2))) > 0] = (0, 255, 255)  # centreline

    out = np.hstack([img, overlay])
    cv2.imwrite("crack_result.png", out)

    area_pct = 100 * mask.mean()
    print(f"Crack pixels : {mask.sum()} ({area_pct:.2f}% of image)")
    print(f"Crack length : ~{int(skel.sum())} px")
    if widths.size:
        print(f"Mean / max width: {widths.mean():.1f} / {widths.max():.1f} px")
    print("Saved crack_result.png (left: original, right: detection)")
