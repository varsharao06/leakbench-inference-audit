"""Optional local primitives adapted from the two benchmark scripts.
No dataset reader, model architecture, checkpoint loading or image export.
"""

import random
import statistics
import time

import cv2
import numpy as np


def linear_kernel(L, angle):
    L = max(3, int(L) | 1)
    k = np.zeros((L, L), np.float32)
    k[L // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((L / 2 - 0.5, L / 2 - 0.5), angle, 1.0)
    k = cv2.warpAffine(k, M, (L, L), flags=cv2.INTER_LINEAR)
    s = k.sum()
    return k / s if s > 0 else None


def disk_kernel(L):
    L = max(3, int(L) | 1)
    y, x = np.ogrid[:L, :L]
    c = L // 2
    k = (((x - c) ** 2 + (y - c) ** 2) <= (L / 2) ** 2).astype(np.float32)
    return k / k.sum()


def blur(img, kind, L352, rng):
    """L352 is the kernel length at 352 px; scale to this frame's height."""
    if L352 <= 0:
        return img
    h = img.shape[0]
    L = max(3, round(L352 * h / 352.0) | 1)
    k = disk_kernel(L) if kind == "defocus" else linear_kernel(L, rng.uniform(0, 180))
    return cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REFLECT101)


def decide(p, tau=0.995, min_area=1):
    """Returns (alarm, kept_mask). Fixed component rule from the original sweep."""
    n, lab, st, _ = cv2.connectedComponentsWithStats((p > 0.5).astype(np.uint8), 8)
    keep = np.zeros(p.shape, bool)
    for c in range(1, n):
        m = lab == c
        if float(p[m].max()) >= tau and int(st[c, cv2.CC_STAT_AREA]) >= min_area:
            keep |= m
    return keep.any(), keep


def stat(ts):
    ts = sorted(ts)
    return {
        "mean_ms": round(statistics.mean(ts), 2),
        "p50_ms": round(ts[len(ts) // 2], 2),
        "p95_ms": round(ts[int(0.95 * len(ts))], 2),
        "fps": round(1000 / statistics.mean(ts), 1),
    }


def time_callable(fn, synchronize, warm=10, iters=50):
    """Measure a local callback. Use device synchronization for asynchronous work."""
    if iters < 1 or warm < 0:
        raise ValueError("Invalid iteration count.")
    for _ in range(warm):
        fn()
    synchronize()
    samples = []
    for _ in range(iters):
        start = time.perf_counter()
        fn()
        synchronize()
        samples.append((time.perf_counter() - start) * 1000)
    return stat(samples)


def score(frames, predict, kind="linear", level=0, seed=42):
    """Consume local (BGR image, binary mask or None) pairs. None denotes a negative.
    predict returns a native-resolution 2-D probability map. No rows are saved.
    """
    if kind not in {"linear", "defocus"} or level < 0:
        raise ValueError("Unknown condition.")
    rng = random.Random(seed)
    n = positive = alarms = negative = 0
    dice = 0.0
    for frame, target in frames:
        prob = np.asarray(predict(blur(frame, kind, level, rng)))
        if (
            prob.shape != frame.shape[:2]
            or not np.isfinite(prob).all()
            or prob.min() < 0
            or prob.max() > 1
        ):
            raise ValueError("Expected native-size probabilities.")
        alarm, keep = decide(prob)
        if target is None:
            negative += 1
            alarms += int(alarm)
        else:
            target = np.asarray(target)
            if (
                target.shape != prob.shape
                or not np.isin(target, [0, 1, 255]).all()
                or not target.any()
            ):
                raise ValueError("Expected a nonempty binary positive mask.")
            truth = target > 0
            overlap = int((truth & keep).sum())
            positive += int(overlap > 0)
            n += 1
            dice += 2 * overlap / (int(keep.sum()) + int(truth.sum()))
    return {
        "positive_frames": n,
        "hits": positive,
        "mean_dice": dice / n if n else None,
        "negative_frames": negative,
        "alarms": alarms,
    }
