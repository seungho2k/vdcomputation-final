"""2D poses (COCO-17) of the main people in a video, for the viewer's clips.

Boxes come from RT-DETR (PekingU/rtdetr_r50vd_coco_o365) and keypoints from ViTPose++-L
(usyd-community/vitpose-plus-large, with flip test). Both are Apache-2.0 weights run through transformers and
fetched from Hugging Face on first use.

`extract` keeps every person in every frame ("raw"). `select` then keeps the main `people` persons,
following each from frame to frame. `clean` fixes left/right flips, fills short gaps and lightly smooths.
"""
from __future__ import annotations

import numpy as np

DET_ID = "PekingU/rtdetr_r50vd_coco_o365"
POSE_ID = "usyd-community/vitpose-plus-large"
FLIP_PAIRS = ((1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16))
BODY = (5, 6, 11, 12, 13, 14, 15, 16)          # shoulders, hips, knees, ankles: how much of a body is seen
UPPER = (0, 5, 6, 7, 8, 9, 10)                 # nose, shoulders, elbows, wrists: for close-ups (no legs in view)
HIPS = (11, 12)


def default_device() -> str:
    """cuda (the first GPU), else mps (Apple), else cpu."""
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def devices() -> list[str]:
    """Every CUDA GPU (cuda:0, cuda:1, ...), else the one default device."""
    import torch
    n = torch.cuda.device_count() if torch.cuda.is_available() else 0
    return [f"cuda:{k}" for k in range(n)] if n else [default_device()]


class PoseModel:
    def __init__(self, pose_id: str = POSE_ID, det_id: str = DET_ID, device: str | None = None, half: bool = True):
        import torch
        from transformers import AutoProcessor, RTDetrForObjectDetection, VitPoseForPoseEstimation
        self.torch = torch
        self.dev = device or default_device()
        if self.dev.startswith("cuda"):
            torch.cuda.set_device(self.dev)
            torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        self.det_proc = AutoProcessor.from_pretrained(det_id)
        self.det = RTDetrForObjectDetection.from_pretrained(det_id).to(self.dev).eval()
        self.pose_proc = AutoProcessor.from_pretrained(pose_id)
        self.pose = VitPoseForPoseEstimation.from_pretrained(pose_id).to(self.dev).eval()
        # fp16 on a GPU: pose ~4x and detection ~1.5x faster on MPS; boxes move < 2 px, keypoints ~0.02 px (median)
        self.dtype = torch.float16 if half and self.dev != "cpu" else torch.float32
        self.pose.to(self.dtype)
        self.det.to(self.dtype)
        self.moe = getattr(self.pose.config.backbone_config, "num_experts", 1) > 1   # ViTPose++: COCO head = 0
        self.flip = torch.tensor(FLIP_PAIRS, device=self.dev)

    def people(self, rgbs: list[np.ndarray], thr: float = 0.3) -> list[tuple[np.ndarray, np.ndarray]]:
        """For each image: person boxes (k, 4) as x0, y0, x1, y1 in pixels, and their scores (k,). One batch."""
        torch = self.torch
        with torch.no_grad():
            inp = self.det_proc(images=rgbs, return_tensors="pt")
            out = self.det(**{k: v.to(self.dev, self.dtype) if v.is_floating_point() else v.to(self.dev)
                              for k, v in inp.items()})
            out.logits, out.pred_boxes = out.logits.float(), out.pred_boxes.float()
        sizes = torch.tensor([im.shape[:2] for im in rgbs])
        res = self.det_proc.post_process_object_detection(out, target_sizes=sizes, threshold=thr)
        got = []
        for r in res:
            keep = (r["labels"] == 0).cpu()
            got.append((r["boxes"].cpu()[keep].numpy(), r["scores"].cpu()[keep].numpy()))
        return got

    def keypoints(self, rgbs: list[np.ndarray], boxes: list[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray]]:
        """For each image and its boxes (k, 4) as x0, y0, x1, y1: keypoints (k, 17, 2) in pixels and their scores
        (k, 17). All the boxes of all the images go through the model as one batch."""
        empty = (np.zeros((0, 17, 2), np.float32), np.zeros((0, 17), np.float32))
        todo = [k for k, b in enumerate(boxes) if len(b)]
        if not todo:
            return [empty] * len(rgbs)
        torch = self.torch
        bs = []
        for k in todo:
            b = np.asarray(boxes[k], np.float32).copy()
            b[:, 2:] -= b[:, :2]                                      # COCO format: x, y, w, h
            bs.append(b)
        with torch.no_grad():
            px = self.pose_proc([rgbs[k] for k in todo], boxes=bs, return_tensors="pt")["pixel_values"]
            px = px.to(self.dev, self.dtype)
            kw = {"dataset_index": torch.zeros(len(px), dtype=torch.long, device=self.dev)} if self.moe else {}
            out = self.pose(pixel_values=px, **kw)
            flipped = self.pose(pixel_values=px.flip(-1), flip_pairs=self.flip, **kw)
            out.heatmaps = 0.5 * (out.heatmaps.float() + flipped.heatmaps.float())
        res = self.pose_proc.post_process_pose_estimation(out, boxes=bs)
        got = [empty] * len(rgbs)
        for k, r in zip(todo, res):
            got[k] = (np.stack([p["keypoints"].cpu().numpy() for p in r]).astype(np.float32),
                      np.stack([p["scores"].cpu().numpy() for p in r]).astype(np.float32))
        return got


def extract(frames, model: PoseModel, max_people: int = 3, progress=None, batch: int = 8) -> list[dict]:
    """The people in every frame: [{boxes, box_scores, kp, kp_scores}] per frame (frames: BGR images), `batch`
    frames at a time. Only the max_people largest confident boxes get keypoints."""
    out = []

    def run(bgrs):
        rgbs = [np.ascontiguousarray(f[..., ::-1]) for f in bgrs]
        tops = []
        for boxes, bs in model.people(rgbs):
            top = np.argsort(-bs * (boxes[:, 3] - boxes[:, 1]))[:max_people]
            tops.append((boxes[top], bs[top]))
        for (boxes, bs), (kp, ks) in zip(tops, model.keypoints(rgbs, [b for b, _ in tops])):
            out.append(dict(boxes=boxes.astype(np.float32), box_scores=bs.astype(np.float32), kp=kp, kp_scores=ks))
        if progress:
            progress(len(out))

    pending = []
    for bgr in frames:
        pending.append(bgr)
        if len(pending) == batch:
            run(pending)
            pending = []
    if pending:
        run(pending)
    return out


def shot_cuts(path: str, thr: float = 0.4) -> list[int]:
    """The frames of a video where a new shot starts (a camera cut): the colour histogram of a small copy changes
    by more than `thr` (Bhattacharyya distance) from the frame before."""
    import cv2
    cap = cv2.VideoCapture(path)
    cuts, prev, i = [], None, 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        h = cv2.calcHist([cv2.resize(img, (160, 90))], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3)
        h = cv2.normalize(h, h).flatten()
        if prev is not None and cv2.compareHist(prev, h, cv2.HISTCMP_BHATTACHARYYA) > thr:
            cuts.append(i)
        prev, i = h, i + 1
    cap.release()
    return cuts


def select(raw: list[dict], people: int = 2, min_body: float = 0.35, body_joints: tuple[int, ...] = BODY,
           cuts=(), reacquire: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Follow the `people` main persons through the frames.

    Candidates are persons whose body (body_joints: shoulders, hips, knees, ankles; UPPER for close-ups that show
    only the upper body) is seen with mean score >= min_body; the
    first frame with enough of them starts the tracks, ordered left to right. Each later frame is matched to the
    tracks (Hungarian, on the mean joint distance to each track's predicted pose, relative to its size).
    The tracks start again (the main persons chosen afresh) at every frame in `cuts` (a new camera shot, where
    the people are elsewhere and at another size) and once every track has been unseen for `reacquire` frames.
    Returns uv (n, people, 17, 2) with NaN where a person was not found, and scores (n, people, 17)."""
    from scipy.optimize import linear_sum_assignment
    n = len(raw)
    uv = np.full((n, people, 17, 2), np.nan, np.float32)
    sc = np.zeros((n, people, 17), np.float32)
    last: list[tuple[int, np.ndarray] | None] = [None] * people   # (frame, pose) of each track's last match
    prev: list[tuple[int, np.ndarray] | None] = [None] * people
    started = False
    cuts = set(cuts)
    for i, r in enumerate(raw):
        lost = reacquire is not None and all(t is None or i - t[0] > reacquire for t in last)
        if started and (i in cuts or lost):                       # a new shot: choose the people again
            started = False
            last, prev = [None] * people, [None] * people
        kp, ks = r["kp"], r["kp_scores"]
        if len(kp) == 0:
            continue
        body = ks[:, body_joints].mean(1)
        cand = [k for k in np.argsort(-body * _height(kp)) if body[k] >= min_body]
        if not started:
            if len(cand) < people:
                continue
            cand = sorted(cand[:people], key=lambda k: np.nanmean(kp[k][HIPS, 0]))
            for p, k in enumerate(cand):
                uv[i, p], sc[i, p], last[p] = kp[k], ks[k], (i, kp[k])
            started = True
            continue
        if not cand:
            continue
        dist = np.full((people, len(cand)), 1e6)                 # mean joint distance / body size
        gate = np.zeros(people)
        for p in range(people):
            if last[p] is None:
                continue
            j, pose = last[p]
            pred = pose
            if prev[p] is not None and i - j <= 2:               # constant velocity over a short step
                pred = pose + (pose - prev[p][1]) * (i - j) / max(j - prev[p][0], 1)
            size = max(_height(pose[None])[0], 40.0)
            for c, k in enumerate(cand):
                d = np.linalg.norm(kp[k] - pred, axis=-1)
                w = ks[k] > 0.3
                ratio = _height(kp[k][None])[0] / size
                if 0.5 <= ratio <= 2.0:                           # zooms are gradual: about the same size
                    dist[p, c] = (np.mean(d[w]) if w.any() else np.mean(d)) / size
            # how far this person can have gone: 0.6 body sizes from one frame to the next, more after a gap
            # (a handheld camera may have moved), anywhere after ~2 s out of view
            gate[p] = 0.6 + 0.15 * (i - j - 1)
        gap_penalty = np.array([0.1 * min(i - last[p][0] - 1, 10) if last[p] is not None else 0.0
                                for p in range(people)])
        ok = dist <= gate[:, None]
        cost = np.where(ok, dist + gap_penalty[:, None], 1e6)   # recently seen tracks win ties
        rows, cols = linear_sum_assignment(cost)
        for p, c in zip(rows, cols):
            if not ok[p, c]:                                      # too far from where this person was: not them
                continue
            k = cand[c]
            uv[i, p], sc[i, p] = kp[k], ks[k]
            prev[p], last[p] = last[p], (i, kp[k])
    return uv, sc


def _height(kp: np.ndarray) -> np.ndarray:
    """Rough body size (k,) in pixels: the larger of the keypoints' vertical and horizontal extents."""
    ext = np.nanmax(kp, axis=1) - np.nanmin(kp, axis=1)
    return np.maximum(ext[:, 1], ext[:, 0])


def clean(uv: np.ndarray, sc: np.ndarray, fps: float, min_score: float = 0.25, max_gap_s: float = 0.4,
          smooth_s: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """Fix left/right flips, drop weak joints, fill short gaps, smooth (zero phase).

    Returns uv (n, P, 17, 2) with NaN where a person is absent, and present (n, P)."""
    from scipy.signal import savgol_filter
    uv = uv.astype(np.float64).copy()
    n, P = uv.shape[:2]
    present = np.asarray(np.isfinite(uv[..., 0]).all(-1))
    for p in range(P):
        for a, b in FLIP_PAIRS:
            _unflip(uv[:, p], a, b, present[:, p])
    weak = sc < min_score
    uv[weak] = np.nan
    max_gap = max(1, int(round(max_gap_s * fps)))
    win = max(5, int(round(smooth_s * fps)) | 1)
    for p in range(P):
        present[:, p] = _fill_mask(present[:, p], max_gap)
        for j in range(17):
            for c in range(2):
                x = uv[:, p, j, c]
                x[:] = _interp(x, max_gap)
                ok = np.isfinite(x)
                for s, e in _runs(ok):                        # smooth each continuous stretch on its own
                    if e - s >= win:
                        x[s:e] = savgol_filter(x[s:e], win, 2)
        # a present person keeps every joint: long gaps take the nearest known value
        for j in range(17):
            for c in range(2):
                x = uv[:, p, j, c]
                ok = np.isfinite(x)
                if ok.any():
                    idx, t = np.where(ok)[0], np.arange(n)
                    pos = np.searchsorted(idx, t)
                    after, before = idx[np.clip(pos, 0, len(idx) - 1)], idx[np.clip(pos - 1, 0, len(idx) - 1)]
                    nearest = np.where(np.abs(before - t) < np.abs(after - t), before, after)
                    x[~ok] = x[nearest[~ok]]
        uv[~present[:, p], p] = np.nan
    return uv.astype(np.float32), present


def _unflip(X: np.ndarray, a: int, b: int, valid: np.ndarray):
    """Swap joints a / b in the frames where the pose model put them the other way round (Viterbi on motion)."""
    idx = np.where(valid & np.isfinite(X[:, a, 0]) & np.isfinite(X[:, b, 0]))[0]
    if len(idx) < 2:
        return
    A, B = X[idx, a], X[idx, b]
    m = len(idx)
    cost = np.zeros((m, 2))
    back = np.zeros((m, 2), np.int8)
    cost[0] = (0.0, 1.0)                                          # a slight preference for the model's labels
    for t in range(1, m):
        for s in (0, 1):
            ca, cb = (A[t], B[t]) if s == 0 else (B[t], A[t])
            opts = []
            for r in (0, 1):
                pa, pb = (A[t - 1], B[t - 1]) if r == 0 else (B[t - 1], A[t - 1])
                opts.append(cost[t - 1, r] + np.linalg.norm(ca - pa) + np.linalg.norm(cb - pb))
            back[t, s] = int(np.argmin(opts))
            cost[t, s] = min(opts) + (1.0 if s else 0.0)
    s = int(np.argmin(cost[-1]))
    swap = np.zeros(m, bool)
    for t in range(m - 1, -1, -1):
        swap[t] = s == 1
        s = back[t, s]
    rows = idx[swap]
    X[rows, a], X[rows, b] = X[rows, b].copy(), X[rows, a].copy()


def _runs(ok: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate([[0], ok.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def _interp(x: np.ndarray, max_gap: int) -> np.ndarray:
    """Linear interpolation across interior NaN gaps of at most max_gap samples."""
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return x
    out = x.copy()
    for s, e in _runs(~ok):
        if s == 0 or e == len(x) or e - s > max_gap:
            continue
        out[s:e] = np.interp(np.arange(s, e), [s - 1, e], [x[s - 1], x[e]])
    return out


def _fill_mask(m: np.ndarray, max_gap: int) -> np.ndarray:
    out = m.copy()
    for s, e in _runs(~m):
        if s > 0 and e < len(m) and e - s <= max_gap:
            out[s:e] = True
    return out
