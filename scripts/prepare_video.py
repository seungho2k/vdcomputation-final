"""Prepare a video clip for the viewer: trim it, find the 2D poses of its main people, clean them.

    uv run python scripts/prepare_video.py SOURCE NAME [--start S] [--end S] [--people 2]

SOURCE is a video file or an http(s) URL (downloaded once into .cache/videos/src/). Writes into .cache/videos/:
NAME.mp4 (the trimmed frames, H.264), NAME.npz (keypoints for the viewer) and NAME.raw.pkl (the detected people).
`--reselect` redoes the selection and cleaning from NAME.raw.pkl without the models. It can also narrow the
clip with --start / --end (seconds of the source; NAME.mp4 is cut again, NAME.raw.pkl keeps its full range).
Models (see src/video_pose.py) are fetched from Hugging Face on first use, about 1.9 GB.

Devices: every CUDA GPU, else Apple's MPS, else the CPU (`--devices cuda:0,cuda:1` to choose). With more than one
GPU the frames are split into one contiguous range per GPU, each found by its own process; the ranges are joined
before the selection, so the result is the same as with one. Frames go through the models `--batch` at a time.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys
import threading
import time
import traceback
import urllib.parse
import urllib.request

import cv2
import imageio.v2 as imageio
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import video_pose as vp  # noqa: E402

OUT = os.path.join(ROOT, ".cache/videos")


def fetch(src: str) -> str:
    if not src.startswith(("http://", "https://")):
        return src
    path = os.path.join(OUT, "src", urllib.parse.unquote(src.split("?")[0].rsplit("/", 1)[-1]))
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print("downloading", src)
        req = urllib.request.Request(src, headers={"User-Agent": "vdc-student-project-fetch/0.1 (python urllib)"})
        with urllib.request.urlopen(req) as r, open(path + ".part", "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        os.replace(path + ".part", path)
    return path


def write_frames(path: str, i0: int, i1: int, out: str, fps: float):
    """Copy source frames [i0, i1) into an H.264 file; yields each BGR frame as it is written."""
    cap = cv2.VideoCapture(path)
    writer = imageio.get_writer(out, fps=fps, codec="libx264", quality=None, macro_block_size=2,
                                pixelformat="yuv420p", ffmpeg_params=["-crf", "14", "-preset", "slow"])
    k = 0
    while k < i1:
        ok, img = cap.read()
        if not ok:
            break
        if k >= i0:
            writer.append_data(img[..., ::-1])
            yield img
        k += 1
    writer.close()
    cap.release()


def read_frames(path: str, i0: int, i1: int):
    """Source frames [i0, i1) as BGR images (the frames before i0 are decoded and dropped: frame-exact)."""
    cap = cv2.VideoCapture(path)
    k = 0
    while k < i1:
        ok = cap.grab() if k < i0 else False
        if k >= i0:
            ok, img = cap.read()
        if not ok:
            break
        if k >= i0:
            yield img
        k += 1
    cap.release()


def _worker(slot: int, path: str, i0: int, i1: int, device: str, max_people: int, batch: int, q):
    """One GPU's range of frames (its own process): progress and the result go back through q."""
    try:
        model = vp.PoseModel(device=device)
        raw = vp.extract(read_frames(path, i0, i1), model, max_people, lambda k: q.put(("p", slot, k)), batch)
        q.put(("done", slot, raw))
    except BaseException:                                                       # noqa: BLE001
        q.put(("error", slot, traceback.format_exc()))


def extract_parallel(path: str, i0: int, i1: int, out: str, fps: float, devs: list[str], max_people: int,
                     batch: int, progress) -> list[dict]:
    """vp.extract over [i0, i1) split into one range per device, each in its own process, while this process
    writes the clip's mp4; the ranges' results joined in order."""
    n, k = i1 - i0, len(devs)
    cuts = [i0 + n * j // k for j in range(k + 1)]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_worker, args=(j, path, cuts[j], cuts[j + 1], d, max_people, batch, q), daemon=True)
             for j, d in enumerate(devs)]
    for p in procs:
        p.start()
    writer = threading.Thread(target=lambda: [None for _ in write_frames(path, i0, i1, out, fps)], daemon=True)
    writer.start()
    done, counts = {}, [0] * k
    while len(done) < k:
        kind, slot, val = q.get()
        if kind == "p":
            counts[slot] = val
            progress(sum(counts))
        elif kind == "done":
            done[slot] = val
        else:
            for p in procs:
                p.kill()
            sys.exit(f"{devs[slot]} failed:\n{val}")
    for p in procs:
        p.join()
    writer.join()
    return [f for j in range(k) for f in done[j]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source")
    ap.add_argument("name")
    ap.add_argument("--start", type=float, default=0.0, help="seconds")
    ap.add_argument("--end", type=float, default=None, help="seconds (default: the end)")
    ap.add_argument("--people", type=int, default=2, help="how many main people to follow")
    ap.add_argument("--max-people", type=int, default=None, help="people per frame given keypoints (default people + 1)")
    ap.add_argument("--names", default=None,
                    help="comma-separated names of the people, in their left-to-right order in the first frame where "
                         "all are seen (default: left,right for two people)")
    ap.add_argument("--upper", action="store_true",
                    help="close-ups: pick people by their upper body (nose, shoulders, elbows, wrists) instead of "
                         "shoulders, hips and legs, which such shots leave out (track nose or a shoulder then)")
    ap.add_argument("--reselect", action="store_true", help="reuse NAME.raw.pkl: selection and cleaning only")
    ap.add_argument("--credit", default="", help="source / licence note stored with the clip")
    ap.add_argument("--devices", default=None,
                    help="comma-separated torch devices (default: every CUDA GPU, else mps, else cpu)")
    ap.add_argument("--batch", type=int, default=None, help="frames per model call (default: 16 on CUDA, else 8)")
    ap.add_argument("--link", default=None,
                    help="JSON stored in the clip's info as `link`: the original's url, offset_s (the time in the "
                         "original of SOURCE's first frame), title, channel ... (the viewer links to it)")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    base = os.path.join(OUT, a.name)

    if a.reselect:
        meta = pickle.load(open(base + ".raw.pkl", "rb"))
        fps, s0, n_raw = meta["fps"], meta["start_frame"], len(meta["raw"])
        i0 = max(s0, int(round(a.start * fps)))
        i1 = s0 + n_raw if a.end is None else min(s0 + n_raw, int(round(a.end * fps)))
        raw = meta["raw"][i0 - s0:i1 - s0]
        if (i0, i1) != (s0, s0 + n_raw) or not os.path.exists(base + ".mp4"):
            print(f"cutting source frames {i0}-{i1} into {a.name}.mp4")
            for _ in write_frames(fetch(meta["source"]), i0, i1, base + ".mp4", fps):
                pass
    else:
        path = fetch(a.source)
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        size = (int(cap.get(3)), int(cap.get(4)))
        cap.release()
        i0 = int(round(a.start * fps))
        i1 = count if a.end is None else min(count, int(round(a.end * fps)))
        devs = a.devices.split(",") if a.devices else vp.devices()
        batch = a.batch or (16 if devs[0].startswith("cuda") else 8)
        max_people = a.max_people or a.people + 1
        print(f"poses on {', '.join(devs)}, {batch} frames a batch", flush=True)
        t0 = time.time()
        total = i1 - i0
        shown = [0.0]

        def progress(k):
            el = time.time() - t0
            if k and (el - shown[0] >= 1 or k == total):                  # about once a second
                shown[0] = el
                print(f"\r{k}/{total} frames, {el:.0f} s, ~{el / k * (total - k):.0f} s left", end="", flush=True)
        if len(devs) > 1:
            raw = extract_parallel(path, i0, i1, base + ".mp4", fps, devs, max_people, batch, progress)
        else:
            raw = vp.extract(write_frames(path, i0, i1, base + ".mp4", fps), vp.PoseModel(device=devs[0]),
                             max_people, progress, batch)
        print(f"\nposes: {total / (time.time() - t0):.1f} frames/s", flush=True)
        meta = dict(raw=raw, fps=fps, source=a.source, start_frame=i0, size=size,
                    models=(vp.DET_ID, vp.POSE_ID), credit=a.credit, link=json.loads(a.link) if a.link else None)
        pickle.dump(meta, open(base + ".raw.pkl", "wb"))
    link = json.loads(a.link) if a.link else meta.get("link")

    cuts = vp.shot_cuts(base + ".mp4")                  # the clip's frames, as raw: a new shot chooses afresh
    uv, sc = vp.select(raw, people=a.people, body_joints=vp.UPPER if a.upper else vp.BODY, cuts=cuts,
                       reacquire=int(round(fps)))
    found = np.isfinite(uv[..., 0, 0])
    uv, present = vp.clean(uv, sc, fps)
    if a.names:
        names = tuple(x.strip() for x in a.names.split(","))
        if len(names) != a.people:
            sys.exit(f"--names needs {a.people} names")
    else:
        names = ("left", "right") if a.people == 2 else tuple(f"person {k + 1}" for k in range(a.people))
    if cuts:
        print(f"camera cuts at frames {cuts}: the people are chosen again at each", flush=True)
    np.savez_compressed(base + ".npz", uv=uv, score=sc, present=present, found=found, fps=fps, cuts=np.array(cuts, int),
                        persons=np.array(names), info=json.dumps(dict(
                            source=meta["source"], start_frame=i0, models=meta["models"],
                            credit=a.credit or meta.get("credit", ""), link=link)))
    print(f"{a.name}: {len(uv)} frames at {fps:.3f} fps; found per person {found.mean(0).round(3).tolist()}, "
          f"present after gap filling {present.mean(0).round(3).tolist()}")


if __name__ == "__main__":
    main()
