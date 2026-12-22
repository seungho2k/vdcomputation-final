"""vdc: sports video turned and moved so that a joint stays at the centre of the picture.

    uv run python viewer.py                 # then open http://localhost:8080 (clips: the page's Add clip)

The viewer is a web page (web/) that draws in the browser with WebGL. The video plays in the page and one shader
draws its whole frame, moved, scaled and turned so the tracked joint stays at the canvas centre (and, with a second
joint, the link between the two keeps its direction on screen), at the clip's own frame rate. This script serves
the page and the clips (prepared by scripts/prepare_video.py into .cache/videos/: keypoints as float32, video
with HTTP range requests). It also keeps the panel state in .cache/viewer_state.json and renders exports itself:
it decodes the clip with OpenCV, draws every frame the way the page's shader does (render_frame) and encodes
outputs/CLIP_STAMP.mp4.

Sizes: the zoom is canvas px per source px of the clip (1: the clip's own size); two people overlaid are drawn at
the same size.
"""
from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import ipaddress
import json
import math
import os
import subprocess
import sys
import time
import threading
import urllib.parse
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np


ROOT = os.path.dirname(os.path.abspath(__file__))
PORT = int(os.environ.get("PORT", 8080))
WEB_DIR = os.path.join(ROOT, "web")
OUT_DIR = os.path.join(ROOT, "outputs")
VIDEO_DIR = os.path.join(ROOT, ".cache/videos")          # clips: NAME.mp4 + NAME.npz (scripts/prepare_video.py)
STATE_PATH = os.path.join(ROOT, ".cache/viewer_state.json")
LITE_DIR = os.path.join(VIDEO_DIR, "lite")                # light copies for remote viewers (lite_copy)
# remote viewers (any address but this machine's loopback, e.g. over Tailscale) get the light copies; LITE=1 for
# every viewer, LITE=0 for none. The copy keeps the original's size and only drops the bits the eye does not
# see: the clips are kept at CRF 14 (for exports), the copy is CRF LITE_CRF (18: visually lossless), preset slow.
# LITE_HEIGHT (px, 0: the original's) shrinks it further, at a visible cost when zoomed in.
LITE = os.environ.get("LITE", "auto")
LITE_HEIGHT = int(os.environ.get("LITE_HEIGHT", 0))
LITE_CRF = int(os.environ.get("LITE_CRF", 18))
COCO = ("nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
        "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
        "right_knee", "left_ankle", "right_ankle")
# the joints of a clip: COCO-17 and `hip`, the midpoint of the two hips (the pose model has no pelvis point: the
# Hugging Face ViTPose++ weights carry only the COCO head); left_hip and right_hip stay as joints of their own
JOINTS = COCO + ("hip",)
HIP = len(COCO)
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css",
         ".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg"}
CANVAS_W, CANVAS_H = 1080, 1350
HIPS = (11, 12)
TRACK_JOINTS = [0, 5, 6, 7, 8, 9, 10, HIP, 11, 12, 13, 14, 15, 16]   # head, arms, hip(s), legs (the panel's order)


def video_clips() -> list[str]:
    if not os.path.isdir(VIDEO_DIR):
        return []
    return sorted(f[:-4] for f in os.listdir(VIDEO_DIR)
                  if f.endswith(".npz") and os.path.exists(os.path.join(VIDEO_DIR, f[:-4] + ".mp4")))


def video_info(path: str) -> dict:
    """Frame count and frame rate of the video file. The page maps a frame's presentation time to its index
    with this rate."""
    cap = cv2.VideoCapture(path)
    frames, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), float(cap.get(cv2.CAP_PROP_FPS))
    size = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
    cap.release()
    return dict(frames=frames, video_fps=fps, size=size)


_lite_locks: dict[str, threading.Lock] = {}
_lite_guard = threading.Lock()


def lite_copy(path: str) -> str:
    """A light copy of a clip's video (CRF LITE_CRF, the original's size unless LITE_HEIGHT, no sound, moov
    first) in LITE_DIR, made on first use and again when the original is newer. Only what remote viewers
    download: the keypoints stay in the original's px (the page maps by the original's size, so the copy's own
    size does not matter) and exports render from the original. The sound is sent as it is."""
    os.makedirs(LITE_DIR, exist_ok=True)
    out = os.path.join(LITE_DIR, os.path.basename(path))
    with _lite_guard:
        lock = _lite_locks.setdefault(out, threading.Lock())
    with lock:
        if os.path.exists(out) and os.path.getmtime(out) >= os.path.getmtime(path):
            return out
        ff = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-i", path, "-an"]
        ff += ["-vf", f"scale=-2:'min({LITE_HEIGHT},ih)'"] if LITE_HEIGHT > 0 else []
        ff += ["-c:v", "libx264", "-preset", "slow", "-crf", str(LITE_CRF), "-pix_fmt", "yuv420p",
               "-movflags", "+faststart"]
        tmp = out[:-4] + ".tmp" + out[-4:]
        subprocess.run(ff + [tmp], check=True)
        os.replace(tmp, out)
        return out


def make_lite_copies():
    """Light copies of every clip, in the background, so a remote viewer seldom waits for one."""
    for name in video_clips():
        try:
            lite_copy(os.path.join(VIDEO_DIR, name + ".mp4"))
        except Exception as e:                                               # noqa: BLE001
            print(f"light copy of {name} failed: {e}", flush=True)


def load_video_clip(name: str) -> dict:
    """A prepared video clip: keypoints (n, P, 17, 2) of its P people, NaN where a joint or person is missing."""
    d = np.load(os.path.join(VIDEO_DIR, name + ".npz"))
    uv = d["uv"].astype(np.float32)
    uv[~(np.isfinite(uv).all(-1) & d["present"][..., None])] = np.nan
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)             # neither hip seen: NaN, as for any joint
        hip = np.nanmean(uv[:, :, list(HIPS)], axis=2)               # one hip seen: that one
    uv = np.concatenate([uv, hip[:, :, None]], axis=2)
    path, audio = os.path.join(VIDEO_DIR, name + ".mp4"), os.path.join(VIDEO_DIR, name + ".m4a")
    clip = dict(name=name, uv=uv, persons=[str(x) for x in d["persons"]], fps=float(d["fps"]), path=path,
                audio=audio if os.path.exists(audio) else None,
                info=json.loads(str(d["info"])), **video_info(path))
    clip["n"] = min(len(uv), clip["frames"]) if clip["frames"] > 0 else len(uv)
    return clip


class Library:
    """The prepared clips, each loaded on first request."""

    def __init__(self):
        self.vids = video_clips()
        self.lock = threading.Lock()
        self.clips: dict[str, dict] = {}

    def rescan(self, replaced: str | None = None):
        """Pick up clips added since (and forget a replaced one, so it is loaded again)."""
        with self.lock:
            self.vids = video_clips()
            self.clips.pop(replaced, None)

    def remove(self, name: str) -> list[str]:
        """Delete a clip: every file named after it in VIDEO_DIR, its light copy and its downloaded section in src/
        (names match exactly: removing `a` keeps `a_2`). Exports in outputs/ stay. Refused while it is being
        prepared. Returns the deleted files."""
        if PREPARES.busy(name):
            raise ValueError(f"{name} is being prepared: cancel that first")
        with self.lock:
            if name not in self.vids:
                raise KeyError(f"no clip {name}")
            gone = []
            for folder in (VIDEO_DIR, LITE_DIR, os.path.join(VIDEO_DIR, "src")):
                if not os.path.isdir(folder):
                    continue
                for f in sorted(os.listdir(folder)):
                    path = os.path.join(folder, f)
                    if f.split(".", 1)[0] == name and os.path.isfile(path):
                        os.remove(path)
                        gone.append(os.path.relpath(path, ROOT))
            self.clips.pop(name, None)
            self.vids = video_clips()
        return gone

    def get(self, seq: str) -> dict:
        """The clip, loaded again when its files changed on disk (e.g. prepare_video.py --reselect)."""
        with self.lock:
            if seq not in self.vids:
                raise KeyError(f"no clip {seq}")
            stamp = tuple(os.path.getmtime(os.path.join(VIDEO_DIR, seq + ext)) for ext in (".npz", ".mp4"))
            got = self.clips.get(seq)
            if got is None or got.get("_stamp") != stamp:
                got = self.clips[seq] = load_video_clip(seq)
                got["_stamp"] = stamp
            return got


# ---------------------------------------------------------------------- the picture (same as web/)
def fill_nan(a: np.ndarray) -> np.ndarray:
    """(n, 2) rows with NaN held from the nearest known row (ties: the later one); all unknown: zeros."""
    n = len(a)
    known = np.isfinite(a).all(1)
    if not known.any():
        return np.zeros_like(a)
    idx = np.arange(n)
    prev = np.maximum.accumulate(np.where(known, idx, -1))
    nxt = np.minimum.accumulate(np.where(known, idx, n)[::-1])[::-1]
    pick = np.where(prev < 0, nxt, np.where(nxt >= n, prev, np.where(idx - prev < nxt - idx, prev, nxt)))
    return a[pick]


def joint_series(clip: dict, state: dict, joints, fill: bool = True) -> np.ndarray:
    """(n, 2) mean of the given joints of the tracked person in every frame, gaps filled (fill=False: NaN where
    none of them is seen)."""
    uv = clip["uv"]
    who = clip["persons"].index(state.get("g_person")) if state.get("g_person") in clip["persons"] else 0
    pts = uv[:, who, list(joints)].astype(np.float64)        # (n, k, 2)
    ok = np.isfinite(pts).all(-1)
    m = ok.sum(1)
    mean = np.where(ok[..., None], pts, 0).sum(1) / np.maximum(m, 1)[:, None]
    mean[m == 0] = np.nan
    return fill_nan(mean) if fill else mean


# tracking levels (g_level): 0 the frame held still (its centre at the view's centre), 1 the tracked joint held at
# the centre (moved only), 2 also turned so the link to the second joint (g_align) keeps one direction, 3 also
# stretched along that link so it keeps its median length: both of its ends stand still on screen
MAX_STRETCH = 10.0           # level 3: the stretch along the link is kept within [1 / this, this]


def level_of(state: dict) -> int:
    """The tracking level (0-3). A state from before the levels: `fixed` 0, a second joint 2, else 1. As in
    web/main.js."""
    v = state.get("g_level")
    if isinstance(v, (int, float)) and math.isfinite(v):
        return min(max(int(round(v)), 0), 3)
    if state.get("g_track") == "fixed":
        return 0
    return 2 if state.get("g_align", "off") in JOINTS and state.get("g_align") != state.get("g_track") else 1


def anchor_of(clip: dict, state: dict) -> np.ndarray:
    """(n, 2) source point kept at the view's centre in every frame: the frame's centre at level 0, else the
    tracked joint (or hips midpoint) of the tracked person."""
    n = len(clip["uv"])
    if level_of(state) == 0:
        w, h = clip["size"]
        return np.tile([(w - 1) / 2, (h - 1) / 2], (n, 1)).astype(np.float64)
    track = state.get("g_track", "hip")
    return joint_series(clip, state, [JOINTS.index(track)] if track in JOINTS else HIPS)


def aligning(state: dict) -> bool:
    """The level turns the picture (2 or 3) and the second joint (g_align) is a joint other than the tracked one.
    As in web/main.js."""
    align, track = state.get("g_align", "off"), state.get("g_track", "hip")
    return level_of(state) >= 2 and align in JOINTS and align != track


def align_points(clip: dict, state: dict) -> np.ndarray | None:
    """(n, 2) the second joint (g_align) of the tracked person in every frame, gaps filled; None without one."""
    return joint_series(clip, state, [JOINTS.index(state["g_align"])]) if aligning(state) else None


def link_of(clip: dict, state: dict, anchor: np.ndarray) -> np.ndarray | None:
    """(n, 2) the link from the tracked joint to the second one in every frame (source px); frames where the two
    coincide hold the nearest other frame's. None without a second joint or when it is never known."""
    b = align_points(clip, state)
    if b is None or not len(anchor):
        return None
    d = b - anchor
    d[~(np.linalg.norm(d, axis=1) > 1e-3)] = np.nan
    d = fill_nan(d)
    return d if (np.abs(d).sum(1) > 0).any() else None


def rotation_of(clip: dict, state: dict, link: np.ndarray | None) -> np.ndarray:
    """(n,) rotation of the picture (radians, clockwise on screen) in every frame: the link keeps one direction on
    screen, g_align_angle degrees clockwise from straight up. Zeros without a link. As in web/main.js rotationOf."""
    if link is None:
        return np.zeros(len(clip["uv"]))
    target = math.radians(float(state.get("g_align_angle", 0)) - 90)    # 0° = up on screen (y down: -90°)
    return target - np.arctan2(link[:, 1], link[:, 0])


def stretch_of(clip: dict, state: dict, link: np.ndarray | None) -> np.ndarray:
    """(n,) level 3: the picture's stretch along the link in every frame, so the link keeps its median length over
    the frames where both joints are seen (within MAX_STRETCH); ones otherwise. As in web/main.js stretchOf."""
    n = len(clip["uv"])
    if level_of(state) < 3 or link is None:
        return np.ones(n)
    track = state.get("g_track", "hip")
    a = joint_series(clip, state, [JOINTS.index(track)] if track in JOINTS else HIPS, fill=False)
    b = joint_series(clip, state, [JOINTS.index(state["g_align"])], fill=False)
    seen = np.linalg.norm(b - a, axis=1)
    seen = seen[np.isfinite(seen) & (seen > 1e-3)]
    if not len(seen):
        return np.ones(n)
    return np.clip(float(np.median(seen)) / np.linalg.norm(link, axis=1), 1 / MAX_STRETCH, MAX_STRETCH)


def linear_of(z: float, rot: float, k: float, d) -> np.ndarray:
    """2x2: canvas = this (source - anchor) + centre: z R(rot) K, K the stretch by k along the link d (source
    px; none when k is 1). As in web/main.js placement."""
    c, s = math.cos(rot), math.sin(rot)
    m = z * np.array([[c, -s], [s, c]])
    if k != 1:
        u = np.asarray(d, np.float64) / np.linalg.norm(d)
        m = m @ (np.eye(2) + (k - 1) * np.outer(u, u))
    return m


def views_of(clip: dict, state: dict) -> list[dict]:
    """The views drawn, each the whole frame placed by one person: { state (g_person and g_align_angle set to its
    person's), cy (the row its tracked joint is held at, at the canvas's centre column) }. g_person at the canvas
    centre, or (g_split, two people or more) the person farther away (higher in the picture: mean hip y) at the
    centre of the upper half with g_align_angle and the nearer one at the centre of the lower half with
    g_align_angle2, unless g_split_top / g_split_bottom name them. As in web/main.js viewPeople."""
    persons = clip["persons"]
    if not (state.get("g_split") and len(persons) > 1):
        return [dict(state=state, cy=CANVAS_H / 2)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        hip_y = [float(np.nan_to_num(np.nanmean(clip["uv"][:, p, HIP, 1]))) for p in range(len(persons))]
    by_depth = sorted(range(len(persons)), key=lambda p: hip_y[p])           # far (higher) first
    top = persons.index(state["g_split_top"]) if state.get("g_split_top") in persons else by_depth[0]
    bottom = (persons.index(state["g_split_bottom"]) if state.get("g_split_bottom") in persons
              else next(p for p in reversed(by_depth) if p != top))
    lower = {**state, "g_person": persons[bottom], "g_align_angle": state.get("g_align_angle2", 0)}
    up, down = CANVAS_H / 4, 3 * CANVAS_H / 4                   # the centres of the halves
    return [dict(state={**state, "g_person": persons[top]}, cy=up), dict(state=lower, cy=down)]


def render_frame(rgb: np.ndarray, m: np.ndarray, offset) -> tuple[np.ndarray, np.ndarray]:
    """One view of the page's frame shader on the CPU: the whole frame at canvas = m source + offset (m a 2x2
    matrix: zoom, turn and stretch), pixel centres at integers, bilinear sampling; the frame covers source px
    [-0.5, w - 0.5] x [-0.5, h - 0.5], its edge antialiased over about one canvas px (source px times
    sqrt|det m|). Returns the colour times that coverage (float32, 0-255; black outside) and the coverage
    (overlay: overlay_views)."""
    h, w = rgb.shape[:2]
    m = np.asarray(m, np.float64)
    aff = np.float32([[m[0, 0], m[0, 1], offset[0]], [m[1, 0], m[1, 1], offset[1]]])
    warped = cv2.warpAffine(rgb, aff, (CANVAS_W, CANVAS_H), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    # coverage: the signed distance of each canvas pixel's source position to the frame's edge
    inv = np.linalg.inv(m).astype(np.float32)
    px = np.arange(CANVAS_W, dtype=np.float32)[None, :] - np.float32(offset[0])
    py = np.arange(CANVAS_H, dtype=np.float32)[:, None] - np.float32(offset[1])
    sx = inv[0, 0] * px + inv[0, 1] * py
    sy = inv[1, 0] * px + inv[1, 1] * py
    qx = np.abs(sx - (w - 1) / 2) - w / 2
    qy = np.abs(sy - (h - 1) / 2) - h / 2
    sd = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0)
    a = np.clip(0.5 - sd * np.float32(math.sqrt(abs(np.linalg.det(m)))), 0, 1)
    return warped * a[..., None], a


def overlay_views(parts) -> np.ndarray:
    """Views overlaid as the page's shader does: their sum over max(total coverage, 1), the mean where they
    overlap."""
    total = sum(p for p, _ in parts)
    cover = sum(a for _, a in parts)
    return total / np.maximum(cover, 1)[..., None]


# ---------------------------------------------------------------------- the sound (as in web/sound.js)
SR = 48000


def decode_audio(path: str) -> np.ndarray:
    """(n, 2) float32 samples at SR."""
    out = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", path, "-f", "f32le", "-ac", "2",
                          "-ar", str(SR), "-"], capture_output=True, check=True).stdout
    return np.frombuffer(out, np.float32).reshape(-1, 2).copy()


def trim_of(clip: dict, state: dict) -> tuple[int, int]:
    """The clip's trim: its first and last frame, both kept (g_trim_in / g_trim_out[clip]; default the whole clip).
    As in web/main.js trimOf."""
    n = clip["n"]
    a = (state.get("g_trim_in") or {}).get(clip["name"])
    b = (state.get("g_trim_out") or {}).get(clip["name"])
    first = min(max(int(a), 0), n - 1) if isinstance(a, (int, float)) else 0
    last = min(max(int(b), first), n - 1) if isinstance(b, (int, float)) else n - 1
    return first, last


def sound_of(clip: dict, first: int = 0, last: int | None = None) -> np.ndarray:
    """The clip's own sound over frames first..last (default: the whole clip)."""
    x = decode_audio(clip["audio"])
    last = clip["n"] - 1 if last is None else last
    return x[int(round(first / clip["fps"] * SR)):int(round((last + 1) / clip["fps"] * SR))]


def add_sound(video: str, sound: np.ndarray):
    """Put the sound into the exported video (the video stream is copied)."""
    tmp = video[:-4] + ".tmp.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-i", video, "-f", "f32le", "-ar", str(SR),
                    "-ac", "2", "-i", "-", "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac",
                    "-b:a", "256k", "-shortest", tmp], input=np.ascontiguousarray(sound, np.float32).tobytes(),
                   check=True)
    os.replace(tmp, video)


class Exports:
    """Exports rendered here, each in a background thread: the clip decoded in order, its frames at the chosen
    frame rate drawn by render_frame (and blended into the long exposure), every `step`-th frame written to H.264.
    The page polls the progress."""

    def __init__(self):
        self.lock = threading.Lock()
        self.jobs: dict[str, dict] = {}

    def start(self, req: dict) -> dict:
        clip = LIB.get(str(req["clip"]))
        state = dict(req["state"])
        os.makedirs(OUT_DIR, exist_ok=True)
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        name = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(req["clip"]))
        path = os.path.join(OUT_DIR, f"{name}_{stamp}.mp4")
        first, last = trim_of(clip, state)
        step = max(1, round(clip["fps"] / 30))                  # 50 fps -> every 2nd frame at 25 fps
        job = dict(path=path, file=os.path.basename(path), total=len(range(first, last + 1, step)), frames=0,
                   done=False, error=None, t0=time.time())
        with self.lock:
            eid = f"{stamp}_{len(self.jobs)}"
            self.jobs[eid] = job
        threading.Thread(target=self._run, args=(job, clip, state, first, last, step), daemon=True).start()
        return dict(id=eid, file=job["file"], total=job["total"])

    def _run(self, job: dict, clip: dict, state: dict, first: int, last: int, step: int):
        """The trim's frames first..last (decoded in order from the clip's start). Frames are taken at g_fps (at most the clip's own; a frame in a period already taken is skipped and the
        one before is held), each blended into the long exposure when on (weight 1 - exp(-1 / (trail s * fps))),
        and every `step`-th frame from first is written. As in web/main.js draw."""
        writer = None
        try:
            views = views_of(clip, state)
            for v in views:
                v["anchor"] = anchor_of(clip, v["state"])
                v["link"] = link_of(clip, v["state"], v["anchor"])
                v["rots"] = rotation_of(clip, v["state"], v["link"])
                v["stretch"] = stretch_of(clip, v["state"], v["link"])
                v["z"] = float(state["g_zoom"])                # canvas px per source px, the same for all
            fps = min(float(state.get("g_fps", 60)), clip["fps"])
            trail = bool(state.get("g_trail"))
            alpha = 1 - math.exp(-1 / (max(float(state.get("g_trail_s", 0.5)), 1e-3) * fps)) if trail else 1.0
            writer = imageio.get_writer(job["path"], fps=clip["fps"] / step, codec="libx264", quality=8,
                                        macro_block_size=1)
            cap = cv2.VideoCapture(clip["path"])
            acc, taken = None, -1
            for i in range(first):                            # up to the trim: skipped
                if not cap.grab():
                    break
            for i in range(first, last + 1):
                sample = math.floor(i * fps / clip["fps"] + 1e-9)
                if sample == taken:                            # held: this frame is not shown
                    if not cap.grab():
                        break
                else:
                    ok, bgr = cap.read()
                    if not ok:
                        break
                    taken = sample
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    parts = []
                    for v in views:                            # canvas = m (source - anchor) + the view's centre
                        f = min(i, len(v["anchor"]) - 1)
                        k = float(v["stretch"][f])
                        m = linear_of(v["z"], float(v["rots"][f]), k, v["link"][f] if k != 1 else None)
                        ax, ay = v["anchor"][f]
                        offset = (CANVAS_W / 2 - (m[0, 0] * ax + m[0, 1] * ay), v["cy"] - (m[1, 0] * ax + m[1, 1] * ay))
                        parts.append(render_frame(rgb, m, offset))
                    img = overlay_views(parts)
                    acc = img if acc is None or alpha >= 1 else acc + (img - acc) * np.float32(alpha)
                if (i - first) % step == 0:
                    writer.append_data(np.rint(acc).astype(np.uint8))
                    job["frames"] += 1
            cap.release()
            writer.close()
            writer = None
            if clip["audio"] and state.get("g_sound", True):
                job["stage"] = "sound"
                add_sound(job["path"], sound_of(clip, first, last))
        except Exception as e:                                                   # noqa: BLE001
            job["error"] = f"{type(e).__name__}: {e}"
        finally:
            if writer is not None:
                writer.close()
            job["seconds"] = time.time() - job["t0"]
            job["done"] = True

    def status(self, eid: str) -> dict:
        job = self.jobs.get(eid)
        if job is None:
            raise KeyError(f"no export {eid}")
        return {k: job.get(k) for k in ("file", "frames", "total", "done", "error", "seconds", "stage")}


class Prepares:
    """Clips added from the page: each job runs scripts/fetch_youtube.py (download the section, find the poses)
    in a child process, one job at a time in the order they were added. The page polls the list."""

    def __init__(self):
        self.lock = threading.Lock()
        self.jobs: list[dict] = []
        self.wake = threading.Condition(self.lock)
        threading.Thread(target=self._worker, daemon=True).start()

    def add(self, req: dict) -> dict:
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        from fetch_youtube import MAX_SECONDS, parse_time, valid_name
        url, name = str(req.get("url", "")).strip(), str(req.get("name", "")).strip()
        times = {}
        for k in ("start", "end"):
            try:
                times[k] = parse_time(req.get(k, ""))
            except ValueError:
                raise ValueError(f"{k}: give a time in the video (seconds, m:ss or h:mm:ss)") from None
        start, end = times["start"], times["end"]
        people = int(req.get("people", 1))
        if not url.startswith(("http://", "https://")):
            raise ValueError("the link must start with https://")
        if not end > start:
            raise ValueError("the end must come after the start")
        if end - start > MAX_SECONDS:
            raise ValueError(f"at most {MAX_SECONDS:.0f} s per clip")
        if not valid_name(name):
            raise ValueError("name: letters, digits, - and _ only")
        if people not in (1, 2):
            raise ValueError("people: 1 or 2")
        names = [x.strip() for x in str(req.get("names", "")).split(",") if x.strip()]
        if names and len(names) != people:
            raise ValueError(f"give {people} name(s) for the people, or none")
        with self.lock:
            busy = any(j["name"] == name and j["state"] in ("queued", "running") for j in self.jobs)
            if busy or (name in video_clips() and not req.get("replace")):
                raise ValueError(f"a clip named {name} exists already (tick replace to redo it)")
            job = dict(id=f"p{len(self.jobs)}", name=name, url=url, start=start, end=end, people=people,
                       names=",".join(names), replace=bool(req.get("replace")), state="queued", line="",
                       proc=None, t0=None, seconds=None)
            self.jobs.append(job)
            self.wake.notify()
        return self.view(job)

    def cancel(self, jid: str) -> dict:
        with self.lock:
            job = next((j for j in self.jobs if j["id"] == jid), None)
            if job is None:
                raise KeyError(f"no job {jid}")
            if job["state"] == "queued":
                job["state"], job["line"] = "cancelled", ""
            elif job["state"] == "running" and job["proc"] is not None:
                job["state"] = "cancelled"
                try:                                   # the script and its children (yt-dlp, the pose models)
                    os.killpg(job["proc"].pid, 15)
                except ProcessLookupError:
                    pass
        return self.view(job)

    @staticmethod
    def view(job: dict) -> dict:
        out = {k: job[k] for k in ("id", "name", "url", "start", "end", "people", "state", "line", "seconds")}
        if job["t0"] and job["seconds"] is None:
            out["seconds"] = time.time() - job["t0"]
        return out

    def busy(self, name: str) -> bool:
        """A clip of this name is queued or being prepared."""
        with self.lock:
            return any(j["name"] == name and j["state"] in ("queued", "running") for j in self.jobs)

    def list(self) -> list[dict]:
        with self.lock:
            return [self.view(j) for j in self.jobs[-12:]]

    def _worker(self):
        while True:
            with self.lock:
                while not (job := next((j for j in self.jobs if j["state"] == "queued"), None)):
                    self.wake.wait()
                job["state"], job["t0"] = "running", time.time()
                cmd = [sys.executable, "-u", os.path.join(ROOT, "scripts/fetch_youtube.py"), job["url"],
                       f"{job['start']:.3f}", f"{job['end']:.3f}", job["name"], "--people", str(job["people"])]
                cmd += ["--names", job["names"]] if job["names"] else []
                cmd += ["--force"] if job["replace"] else []
                job["proc"] = proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE,
                                                      stderr=subprocess.STDOUT, bufsize=0,
                                                      start_new_session=True)
            buf, tail = b"", []
            while chunk := proc.stdout.read(256):              # progress lines end in \r or \n
                buf += chunk
                *lines, buf = buf.replace(b"\r", b"\n").split(b"\n")
                for ln in lines:
                    t = ln.decode("utf-8", "replace").strip()
                    if t:
                        job["line"] = t[:200]
                        tail = (tail + [t])[-20:]
            code = proc.wait()
            with self.lock:
                job["proc"], job["seconds"] = None, time.time() - job["t0"]
                if job["state"] == "cancelled":
                    job["line"] = "cancelled"
                elif code == 0:
                    job["state"] = "done"
                else:
                    job["state"] = "failed"
                    err = [t for t in tail if "rror" in t or "failed" in t or "must" in t or "exists" in t]
                    job["line"] = (err[-1] if err else tail[-1] if tail else f"exit {code}")[:300]
            if job["state"] == "done":
                LIB.rescan(job["name"])
                if LITE != "0":
                    threading.Thread(target=make_lite_copies, daemon=True).start()


LIB = Library()
EXPORTS = Exports()
PREPARES = Prepares()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):                       # quiet: the video is fetched in many range requests
        pass

    def handle(self):
        try:
            super().handle()
        except (ConnectionResetError, BrokenPipeError):  # the browser dropped a kept-alive connection
            pass

    # ------------------------------------------------------------------ replies
    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None, cache: str = "no-store"):
        """A reply. cache "no-store": never kept; "revalidate": kept, asked again each time with its ETag (304
        when unchanged); "immutable": kept (the URL names the version). Gzipped when that is worth it."""
        extra = dict(extra or {})
        if cache != "no-store" and code == 200:
            etag = '"' + hashlib.blake2b(body, digest_size=12).hexdigest() + '"'
            if self.headers.get("If-None-Match") == etag:
                self.send_response(304)
                self.send_header("ETag", etag)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            extra["ETag"] = etag
        if len(body) > 512 and "gzip" in self.headers.get("Accept-Encoding", "") and not ctype.startswith(
                ("video/", "audio/", "image/")):
            body = gzip.compress(body, 6)
            extra["Content-Encoding"] = "gzip"
            extra["Vary"] = "Accept-Encoding"
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", {"no-store": "no-store", "revalidate": "no-cache",
                                           "immutable": "private, max-age=31536000, immutable"}[cache])
        for k, v in extra.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _lite(self, q: dict) -> bool:
        """Whether this viewer gets the light copies (lite=0/1 in the URL overrides)."""
        if q.get("lite") in ("0", "1"):
            return q["lite"] == "1"
        if LITE in ("0", "1"):
            return LITE == "1"
        try:
            return not ipaddress.ip_address(self.client_address[0]).is_loopback
        except ValueError:
            return True

    def _json(self, obj, code: int = 200):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def _body(self) -> bytes:
        return self.rfile.read(int(self.headers.get("Content-Length", 0)))

    def _file(self, path: str, ctype: str):
        """A file, with byte ranges (browsers seek in video that way; Safari needs it to play at all). The URL
        carries the clip's version, so the browser may keep what it fetched."""
        size = os.path.getsize(path)
        start, end, code = 0, size - 1, 200
        rng = self.headers.get("Range", "")
        if rng.startswith("bytes="):
            a, _, b = rng[6:].split(",")[0].strip().partition("-")
            if a:
                start, end = int(a), (int(b) if b else size - 1)
            elif b:
                start = max(size - int(b), 0)
            end, code = min(end, size - 1), 206
            if start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "private, max-age=31536000, immutable")
        self.send_header("Content-Length", str(end - start + 1))
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = f.read(min(1 << 20, left))
                if not chunk:
                    break
                self.wfile.write(chunk)
                left -= len(chunk)

    # ------------------------------------------------------------------ routes
    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        q = {k: v[0] for k, v in urllib.parse.parse_qs(url.query).items()}
        try:
            if url.path == "/api/clips":
                LIB.rescan()
                return self._json(dict(clips=LIB.vids, joints=JOINTS, track=TRACK_JOINTS))
            if url.path == "/api/prepare/list":
                return self._json(dict(jobs=PREPARES.list()))
            if url.path == "/api/state":
                state = json.load(open(STATE_PATH)) if os.path.exists(STATE_PATH) else {}
                return self._json(state)
            if url.path == "/api/export/status":
                return self._json(EXPORTS.status(q.get("id", "")))
            if url.path in ("/api/clip", "/api/keypoints", "/video", "/audio"):
                got = LIB.get(q.get("seq", ""))
                lite = self._lite(q)
                if url.path == "/audio":
                    if not got["audio"]:
                        raise KeyError("this clip has no sound")
                    return self._file(got["audio"], "audio/mp4")
                if url.path == "/api/keypoints":
                    return self._send(200, got["uv"].astype("<f4").tobytes(), "application/octet-stream",
                                      cache="immutable")
                if url.path == "/video":
                    return self._file(lite_copy(got["path"]) if lite else got["path"], "video/mp4")
                files = [got["path"], got["path"][:-4] + ".npz"] + ([got["audio"]] if got["audio"] else [])
                ver = f"{max(os.path.getmtime(f) for f in files):.0f}{'l' if lite else ''}"
                return self._json(dict(fps=got["fps"], n=len(got["uv"]), frames=got["frames"],
                                       video_fps=got["video_fps"], size=got["size"], persons=got["persons"],
                                       info=got["info"],
                                       has_audio=bool(got["audio"]), ver=ver, lite=lite))
            name = "index.html" if url.path in ("/", "") else url.path.lstrip("/")
            path = os.path.realpath(os.path.join(WEB_DIR, name))
            if path.startswith(os.path.realpath(WEB_DIR) + os.sep) and os.path.isfile(path):
                return self._send(200, open(path, "rb").read(), TYPES.get(os.path.splitext(path)[1],
                                                                          "application/octet-stream"),
                                  cache="revalidate")
            return self._json(dict(error="not found"), 404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except KeyError as e:
            self._json(dict(error=str(e)), 404)

    def do_POST(self):
        url = urllib.parse.urlparse(self.path)
        try:
            body = self._body()                        # always read: the connection is kept alive
            if url.path == "/api/state":
                path = STATE_PATH
                state = json.loads(body)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path + ".tmp", "w") as f:
                    json.dump(state, f, indent=1)
                os.replace(path + ".tmp", path)
                return self._json(dict(ok=True))
            if url.path == "/api/export/start":
                return self._json(EXPORTS.start(json.loads(body)))
            if url.path == "/api/clip/remove":
                gone = LIB.remove(str(json.loads(body).get("name", "")))
                return self._json(dict(removed=gone, clips=LIB.vids))
            if url.path == "/api/prepare/add":
                return self._json(PREPARES.add(json.loads(body)))
            if url.path == "/api/prepare/cancel":
                return self._json(PREPARES.cancel(str(json.loads(body).get("id", ""))))
            if url.path == "/api/open/outputs":            # the exports' folder, in Finder (this machine)
                os.makedirs(OUT_DIR, exist_ok=True)
                subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", OUT_DIR])
                return self._json(dict(ok=True, path=OUT_DIR))
            return self._json(dict(error="not found"), 404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except ValueError as e:
            self._json(dict(error=str(e)), 400)
        except Exception as e:                                                   # noqa: BLE001
            self._json(dict(error=f"{type(e).__name__}: {e}"), 500)


def main():
    if not LIB.vids:
        print("no clips yet: add one in the page (Add clip), or run scripts/fetch_youtube.py", flush=True)
    if LITE != "0":
        threading.Thread(target=make_lite_copies, daemon=True).start()
    server = ThreadingHTTPServer(("", PORT), Handler)
    server.daemon_threads = True
    print(f"open http://localhost:{PORT} (remote viewers get light copies: LITE={LITE})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
