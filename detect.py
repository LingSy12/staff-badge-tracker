"""Detect one moving staff badge in a fixed-camera video. See README.txt."""
import argparse
import csv
import shutil
import tempfile
import time
import zipfile
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import cv2 as cv
import motion
from motion import intervals

LIMIT = 6


@dataclass
class Sample:
    image: np.ndarray
    width_ratio: float
    frame: int = -1
    rect: tuple = ()
    origin: str = "Reference image"


def sample(image, ratio=0.0, frame=-1, rect=(), origin="Reference image"):
    h, w = image.shape[:2]
    if min(h, w) < 8 or max(h, w) > 12 * min(h, w):
        raise ValueError("Choose a detailed area at least 8 pixels across on each side.")
    if max(h, w) > 800:
        image = cv.resize(
            image, None, fx=800 / max(h, w), fy=800 / max(h, w), interpolation=cv.INTER_AREA
        )
    if cv.meanStdDev(image)[1].max() < 6:
        raise ValueError(
            "Include an edge or a distinctive pattern. This area has too little contrast."
        )
    return Sample(image.copy(), float(ratio), frame, rect, origin)


def save_bank(path, samples):
    data = {f"view_{k}": s.image for k, s in enumerate(samples)}
    np.savez_compressed(path, width_ratios=np.asarray([s.width_ratio for s in samples]), **data)


def load_bank(path):
    with zipfile.ZipFile(path) as z:
        if (
            not 2 <= len(z.infolist()) <= LIMIT + 1
            or sum(f.file_size for f in z.infolist()) > 15000000
        ):
            raise ValueError("Choose a target.npz file saved by Objects.")
    with np.load(path, allow_pickle=False) as bank:
        if "width_ratios" not in bank:
            raise ValueError("Choose target.npz. For badge templates, switch to Badges.")
        rs = bank["width_ratios"]
        if (
            rs.ndim != 1
            or not 1 <= len(rs) <= LIMIT
            or not np.isfinite(rs).all()
            or ((rs < 0) | (rs > 1)).any()
        ):
            raise ValueError("Invalid target sizes.")
        out = []
        for k, r in enumerate(rs):
            a = bank[f"view_{k}"]
            if a.ndim != 3 or a.shape[2] != 3 or a.dtype != np.uint8:
                raise ValueError("Invalid sample.")
            out.append(sample(a, r, origin="Saved target"))
        return out


def centre(box):
    x, y, w, h = box
    return x + w // 2, y + h // 2


@dataclass
class Hit:
    rect: tuple
    source: str
    score: float | None
    view: int


def bank(ss, aspect):
    items = []
    for k, s in enumerate(ss):
        h, w = s.image.shape[:2]
        w0 = max(8, round(s.width_ratio * 480)) if s.width_ratio else 14
        h0 = max(6, round(w0 * h / w * aspect * 360 / 480))
        if w0 > 100 or h0 > 100:
            raise ValueError(
                "Draw around a small badge, or turn off Moving badge filter for large objects."
            )
        p = cv.resize(
            cv.cvtColor(s.image, cv.COLOR_BGR2GRAY), (w0, h0), interpolation=cv.INTER_AREA
        )
        border = np.r_[p[0], p[-1], p[:, 0], p[:, -1]]
        center = np.median(border)
        kind = 1 if center < 50 else 0 if center > 110 else 2
        items.append((p, p.mean(), kind, k))
    return items


def collect(frame, tags, threshold):
    row = []
    for p, mean, kind, k in tags:
        h, w = p.shape
        scores = cv.matchTemplate(frame, p, cv.TM_CCOEFF_NORMED)
        for j in range(6):
            _, score, _, (x, y) = cv.minMaxLoc(scores)
            if score < threshold:
                break
            patch = frame[y : y + h, x : x + w]
            if abs(patch.mean() - mean) < 40 and patch.std() > 9:
                row.append((score, x + w // 2, y + h // 2, kind, k))
            scores[max(0, y - h // 2) : y + h // 2 + 1, max(0, x - w // 2) : x + w // 2 + 1] = -1
    return row


def detect(job, samples, level, work):
    v = cv.VideoCapture(str(job.path))
    fps = v.get(5) or 25.0
    n = int(v.get(7))
    threshold = {"Strict": 0.805, "Balanced": 0.79, "Flexible": 0.755}[level]
    hits = []
    cache = work / "moving-gray.bin"
    try:
        if shutil.disk_usage(work).free < n * 480 * 360 + 30000000:
            raise OSError("Not enough space in the chosen results folder.")
        with cache.open("wb") as stream:
            while True:
                job.tick("moving", len(hits), n, 0, 75)
                ok, img = v.read()
                if not ok:
                    break
                if not hits:
                    H, W = img.shape[:2]
                    tags = bank(samples, W / H)
                if (H, W) != img.shape[:2]:
                    raise ValueError("Split clips that change resolution before detection.")
                gray = cv.cvtColor(
                    cv.resize(img, (480, 360), interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY
                )
                stream.write(gray.tobytes())
                hits.append(collect(gray, tags, threshold))
    finally:
        v.release()
    if not hits or len(hits) + 1 < n:
        raise ValueError("Unable to decode all video frames.")
    frames = np.memmap(cache, dtype=np.uint8, mode="r", shape=(len(hits), 360, 480))
    try:
        job.tick("track", 0, 1, 76, 85)
        verified = motion.track(
            frames,
            [[a[:4] for a in r] for r in hits],
            fps,
            level == "Strict",
            job.check,
            require_motion=True,
        )
    finally:
        frames._mmap.close()
        del frames
    cache.unlink()

    def box(xy, k):
        w = min(W, max(2, round(tags[k][0].shape[1] * W / 480)))
        h = min(H, max(2, round(tags[k][0].shape[0] * H / 360)))
        x, y = round(xy[0] * W / 480), round(xy[1] * H / 360)
        return max(0, min(W - w, x - w // 2)), max(0, min(H - h, y - h // 2)), w, h

    output = {}
    anchors = []
    for i, (xy, kind, score) in sorted(verified.items()):
        if kind != "badge":
            continue
        k = next(r[4] for r in hits[i] if r[0] == score and r[1] == xy[0] and r[2] == xy[1])
        anchors.append(i)
        output[i] = Hit(box(xy, k), "match", score, k)
    # Copy only the nearest matching box dimensions. Flow coordinates are estimates.
    for i, (xy, kind, score) in verified.items():
        if kind == "flow":
            j = int(np.searchsorted(anchors, i))
            nearest = min(anchors[max(0, j - 1) : j + 1], key=lambda a: abs(a - i))
            output[i] = Hit(box(xy, output[nearest].view), "tracked", None, None)
    return output, len(hits)


def analyze(job, work):
    results, total = detect(job, job.samples, job.level, work)
    v = cv.VideoCapture(str(job.path))
    writer = None
    n = int(v.get(cv.CAP_PROP_FRAME_COUNT))
    fps = v.get(cv.CAP_PROP_FPS) or 25.0
    output = {}
    i = 0
    try:
        with (work / "frames.csv").open("w", newline="") as f:
            table = csv.writer(f)
            table.writerow(
                [
                    "frame",
                    "frame_1based",
                    "seconds",
                    "predicted_present",
                    "x",
                    "y",
                    "source",
                    "match_score",
                    "left",
                    "top",
                    "width",
                    "height",
                    "sample",
                ]
            )
            while True:
                job.tick("export", i, n, 85, 97)
                ok, img = v.read()
                if not ok:
                    break
                if i == 0:
                    H, W = img.shape[:2]
                    if job.writevideo:
                        writer = cv.VideoWriter(
                            str(work / "review.mp4"),
                            cv.VideoWriter_fourcc(*"mp4v"),
                            fps,
                            (W + W % 2, H + H % 2),
                        )
                        if not writer.isOpened():
                            raise RuntimeError(
                                "MP4 encoding unavailable. Clear Save annotated video and try again."
                            )
                if img.shape[:2] != (H, W):
                    raise RuntimeError(
                        "Video resolution changed. Split the video into separate clips."
                    )
                hit = results.get(i)
                x = y = score = view = ""
                rect = ("", "", "", "")
                src = "unconfirmed"
                if hit:
                    rect = hit.rect
                    x, y = centre(rect)
                    view = hit.view + 1 if hit.view is not None else ""
                    src = hit.source
                    if hit.score is not None:
                        score = round(hit.score, 4)
                    output[i] = (rect, src, hit.score)
                table.writerow(
                    [i, i + 1, round(i / fps, 5), int(bool(hit)), x, y, src, score, *rect, view]
                )
                if writer is not None:
                    color = (180, 190, 200)
                    thick = max(1, round(W / 520))
                    if hit:
                        a, b, w, h = rect
                        color = {
                            "match": (115, 237, 40),
                            "tracked": (50, 186, 255),
                            "selected": (255, 173, 63),
                        }[src]
                        cv.rectangle(img, (a, b), (a + w - 1, b + h - 1), color, thick, cv.LINE_AA)
                        cv.drawMarker(img, (x, y), color, cv.MARKER_CROSS, 10, thick)
                    text = f"{i}  /  {i/fps:.2f}s  /  {src.upper()}"
                    scale = max(0.32, min(1, W / 1500))
                    tw, th = cv.getTextSize(text, 0, scale, 1)[0]
                    y0 = H - th - 14 if hit and rect[1] < th + 18 else 0
                    cv.rectangle(img, (0, y0), (tw + 16, y0 + th + 14), (43, 30, 20), -1)
                    cv.putText(img, text, (7, y0 + th + 5), 0, scale, color, 1, cv.LINE_AA)
                    if H % 2 or W % 2:
                        img = cv.copyMakeBorder(img, 0, H % 2, 0, W % 2, cv.BORDER_REPLICATE)
                    writer.write(img)
                i += 1
    finally:
        if writer is not None:
            writer.release()
        v.release()
    if not i or i + 1 < n or total != i:
        raise RuntimeError(f"Video ended unexpectedly after {i} frames. Try a different video.")
    job.tick("export", 1, 2, 97, 99)
    if writer is not None:
        verify = cv.VideoCapture(str(work / "review.mp4"))
        try:
            if not verify.isOpened() or int(verify.get(7)) != i:
                raise RuntimeError("Cannot verify annotated MP4. Try saving CSV only.")
        finally:
            verify.release()
    with (work / "intervals.csv").open("w", newline="") as f:
        table = csv.writer(f)
        table.writerow(
            [
                "start",
                "end_inclusive",
                "first_seconds",
                "last_seconds",
                "count",
                "match",
                "tracked",
                "selected",
            ]
        )
        for a, b in intervals(output):
            kinds = [output[j][1] for j in range(a, b + 1)]
            table.writerow(
                [
                    a,
                    b,
                    round(a / fps, 5),
                    round(b / fps, 5),
                    b - a + 1,
                    *[kinds.count(t) for t in ("match", "tracked", "selected")],
                ]
            )
    if i != total:
        raise ValueError("Could not reread the complete input.")
    return output, i


def select(video):
    """Select crops only. Detection runs independently from frame zero."""
    cap = cv.VideoCapture(str(video))
    n = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    if n < 1:
        raise ValueError("Cannot read video length.")
    title = "Drag slider | S select badge | Enter finish | Esc cancel"
    samples = []
    cv.namedWindow(title, cv.WINDOW_NORMAL)
    cv.resizeWindow(title, 960, 760)
    cv.createTrackbar("Frame", title, 0, max(1, n-1), lambda _: None)
    last = None
    try:
        while len(samples) < LIMIT:
            i = cv.getTrackbarPos("Frame", title)
            if i != last:
                cap.set(cv.CAP_PROP_POS_FRAMES, i)
                ok, frame = cap.read()
                if not ok:
                    raise ValueError("Cannot read this frame.")
                cv.imshow(title, frame)
                last = i
            key = cv.waitKey(40) & 255
            if key == 27 or cv.getWindowProperty(title, cv.WND_PROP_VISIBLE) < 1:
                raise SystemExit("Selection cancelled.")
            if key in (10, 13) and samples:
                break
            if key in (83, 115):
                name = "Draw around badge and a narrow shirt border | Enter accept | C cancel"
                factor = min(1.0, 1060 / frame.shape[1], 650 / frame.shape[0])
                view = cv.resize(frame, None, fx=factor, fy=factor, interpolation=cv.INTER_AREA)
                roi = cv.selectROI(name, view, False, False)
                cv.destroyWindow(name)
                x,y,w,h = (round(j/factor) for j in roi)
                if w and h:
                    try:
                        samples.append(sample(frame[y:y+h,x:x+w], w/frame.shape[1]))
                        print("Accepted view", len(samples))
                    except ValueError as exc:
                        print(exc)
    finally:
        cap.release()
        cv.destroyAllWindows()
    return samples


class Run:
    def __init__(self, args):
        self.path = args.video
        self.writevideo = args.preview
        self.level = args.level
        self.samples = select(args.video) if args.select else load_bank(args.target)
        self.progress = -1

    def check(self):
        pass  # Ctrl+C interrupts the command-line run.

    def tick(self, stage, i, n, a, b):
        pct = int(a + (b-a)*i/max(n,1))
        if pct // 10 > self.progress:
            print(stage, str(pct)+"%", flush=True)
            self.progress = pct // 10


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--out", type=Path, help="New result directory")
    parser.add_argument("--preview", action="store_true", help="Save annotated MP4")
    parser.add_argument("--level", choices=["Strict","Balanced","Flexible"], default="Balanced")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--target", type=Path, default=Path(__file__).with_name("target.npz"))
    group.add_argument("--select", action="store_true", help="Select badge views from input video")
    args = parser.parse_args()
    if not args.video.is_file():
        parser.error("Please supply the path of an existing video.")
    out = args.out or Path(args.video.stem + time.strftime("_%Y%m%d_%H%M%S"))
    if out.exists():
        parser.error("Choose a new results folder.")
    out.parent.mkdir(parents=True, exist_ok=True)
    job = Run(args)
    start = time.monotonic()
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        work = Path(tmp)
        hits, n = analyze(job, work)
        save_bank(work / "target.npz", job.samples)
        work.rename(out)
    print(f"{len(hits)} of {n} frames marked in {time.monotonic()-start:.1f} seconds.")
    print("Inclusive frame ranges", intervals(hits))
    print(out.resolve())


if __name__ == "__main__":
    main()

