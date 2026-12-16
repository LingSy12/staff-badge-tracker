"""Single-wearer offline tracker. All processing coordinates use a 480 x 360 grid."""

import cv2 as cv
import numpy as np

cv.setNumThreads(1)
W, H = 480, 360


def seeds(hits, frames, fps, strict=False, require_motion=False):
    # Reject weak or stationary patterns. Require a moving group of nearby matches.
    radius = max(3, round(0.22 * fps))
    speed = 445 / fps
    result = {}
    for i, row in enumerate(hits):
        best = 0
        for s, x, y, kind in row:
            if s < 0.77:
                continue
            region = frames[i, max(0, y - 17) : y + 18, max(0, x - 17) : x + 18]
            if (kind == 1 and np.median(region) > 45) or (kind == 0 and np.median(region) < 100):
                continue
            nearby = []
            for k in range(max(i - radius, 0), min(len(hits), i + radius + 1)):
                if k == i:
                    continue
                possible = [
                    (q, np.hypot(x - u, y - v))
                    for q, u, v, a in hits[k]
                    if a == kind and q >= 0.755
                ]
                good = [(q, d) for q, d in possible if 2 < d < 4 + speed * abs(i - k)]
                if good:
                    nearby.append(max(good))
            if len(nearby) < 2 or max(d for _, d in nearby) < 9:
                continue
            if max([s] + [q for q, d in nearby]) < (
                0.87 if kind == 2 else (0.875 if kind else 0.83)
            ):
                continue
            rank = s + 0.018 * len(nearby)
            if rank > best:
                best = rank
                result[i] = (np.array([x, y], dtype=float), kind, s)
    # Discard isolated detections and split at physically implausible jumps.
    groups = []
    for i in sorted(result):
        if groups:
            k = groups[-1][-1]
            if (
                i - k <= 2
                and result[i][1] == result[k][1]
                and np.linalg.norm(result[i][0] - result[k][0]) <= 4 + speed * (i - k)
            ):
                groups[-1].append(i)
                continue
        groups.append([i])
    if strict:
        groups = [group for group in groups if max(result[k][2] for k in group) >= 0.90]
    return {
        k: result[k]
        for group in groups
        if len(group) >= 3
        and (
            (not require_motion and result[group[0]][1] != 2)
            or max(np.linalg.norm(result[m][0] - result[group[0]][0]) for m in group) >= 6
        )
        for k in group
    }


def follow(frames, anchors, fps, step, check=None):
    # Pyramidal Lucas-Kanade on a grid around the last chest position.
    # Nearby moving points vote on translation. Velocity helps reject the background.
    out = {}
    offsets = np.array([(x, y) for x in range(-20, 21, 5) for y in range(-20, 21, 5)], np.float32)
    position = None
    for i in range(len(frames)) if step == 1 else reversed(range(len(frames))):
        if check and i % 20 == 0:
            check()
        if i in anchors:
            xy, kind, _ = anchors[i]
            velocity = np.zeros(2)
            if i - step in anchors:
                delta = xy - anchors[i - step][0]
                if np.linalg.norm(delta) < 28:
                    velocity = delta
            position = xy.copy()
            age = still = 0
            continue
        if position is None:
            continue
        age += 1
        if age > round(fps * 1.05):
            position = None
            continue
        points = (offsets + position).astype(np.float32)
        prev = frames[i - step]
        points = points[
            (points[:, 0] >= 0) & (points[:, 0] < W) & (points[:, 1] >= 0) & (points[:, 1] < H)
        ]
        x, y = points.astype(int).T
        if kind != 2:
            points = points[(prev[y, x] < 80) if kind else (prev[y, x] > 95)]
        if len(points) < 6:
            position = None
            continue
        nextpts, ok, err = cv.calcOpticalFlowPyrLK(
            prev, frames[i], points, None, winSize=(19, 19), maxLevel=3
        )
        flow = nextpts - points
        keep = (
            (ok.ravel() == 1) & (err.ravel() < 32) & (np.linalg.norm(flow, axis=1) < 800 / fps + 5)
        )
        if np.linalg.norm(velocity) > 3:
            keep &= np.linalg.norm(flow, axis=1) > 1
        if keep.sum() < 4:
            position = None
            continue
        shift = np.median(flow[keep], axis=0)
        if np.linalg.norm(shift) < 0.9:
            still += 1
        else:
            still = 0
        if still > max(3, 0.23 * fps):
            position = None
            continue
        velocity = 0.25 * velocity + 0.75 * shift
        position += shift
        position = np.clip(position, [2, 2], [W - 3, H - 3])
        out[i] = (position.copy(), age, kind)
    return out


def track(frames, hits, fps, strict=False, check=None, require_motion=False):
    anchors = seeds(hits, frames, fps, strict, require_motion)
    left = follow(frames, anchors, fps, 1, check)
    right = follow(frames, anchors, fps, -1, check)
    results = {}
    for i, (xy, kind, score) in anchors.items():
        results[i] = (xy, "badge", score)
    for i in left.keys() | right.keys():
        options = sorted([d[i] for d in (left, right) if i in d], key=lambda p: p[1])
        xy, age, kind = options[0]
        if len(options) == 2:
            other, b, other_kind = options[1]
            if age > 0.24 * fps and np.linalg.norm(xy - other) > 35:
                continue
            if kind == other_kind and np.linalg.norm(xy - other) < 75:
                xy = (xy * b + other * age) / (age + b)
            elif age > 0.45 * fps:
                continue
        results[i] = (xy, "flow", None)
    # Smooth inferred locations only. Keep measured tag centres unchanged.
    smooth = results.copy()
    for i, (xy, source, _) in results.items():
        if source == "flow" and i - 1 in results and i + 1 in results:
            smooth[i] = ((results[i - 1][0] + 2 * xy + results[i + 1][0]) / 4, source, None)
    # Do not report optical flow on a patch that no longer looks like the shirt.
    for i, (xy, source, _) in list(smooth.items()):
        if source != "flow":
            continue
        x, y = map(round, xy)
        patch = frames[i, max(0, y - 12) : y + 13, max(0, x - 12) : x + 13]
        kind = min((d[i] for d in (left, right) if i in d), key=lambda row: row[1])[2]
        if (kind == 1 and np.median(patch) > 55) or (not kind and np.median(patch) < 85):
            del smooth[i]
    return smooth


def intervals(ids):
    groups = []
    for i in sorted(ids):
        if groups and i == groups[-1][1] + 1:
            groups[-1][1] = i
        else:
            groups.append([i, i])
    return groups


