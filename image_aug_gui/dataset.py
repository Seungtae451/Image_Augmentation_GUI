"""LeRobot dataset access (v2.1 and v3), frame decoding for the preview, and the augmented-dataset export.

Dataset loading follows subtask_labeling_gui: meta/info.json + meta/episodes (v3 parquet or v2.1 episodes.jsonl);
in v3 several episodes share one mp4 and are cut by from_timestamp / to_timestamp.
"""
import json
import multiprocessing as mp
import os
import re
import shutil
import threading
import time
import traceback
from collections import OrderedDict
from fractions import Fraction
from pathlib import Path

import numpy as np

import augment
import augment_torch

TOP_CAMERA = re.compile(r"top|head|overhead|front|high|main|scene|global", re.I)
WRIST_CAMERA = re.compile(r"wrist|hand|gripper", re.I)
ENCODERS = {"av1": "libsvtav1", "h264": "libx264", "hevc": "libx265"}


class Dataset:
    def __init__(self, root):
        self.root = Path(root).expanduser().resolve()
        info_path = self.root / "meta" / "info.json"
        if not info_path.is_file():
            raise ValueError(f"meta/info.json이 없습니다: {self.root}")
        self.info = json.loads(info_path.read_text(encoding="utf-8"))
        self.fps = float(self.info.get("fps") or 30)
        features = self.info.get("features", {})
        self.cams = [k for k, v in features.items() if v.get("dtype") == "video"]
        if not self.cams:
            raise ValueError("video 타입 카메라가 없습니다 (이미지가 parquet 안에 있는 데이터셋은 지원하지 않습니다).")
        self.v3 = str(self.info.get("codebase_version", "")).startswith("v3")
        self.episodes = {int(row["episode_index"]): row for row in self._read_episodes()}
        if not self.episodes:
            raise ValueError("meta/ 에서 에피소드를 찾지 못했습니다.")
        non_wrist = [c for c in self.cams if not WRIST_CAMERA.search(c)]
        self.top = next((c for c in non_wrist if TOP_CAMERA.search(c)), non_wrist[0] if non_wrist else self.cams[0])

    def _read_episodes(self):
        folder = self.root / "meta" / "episodes"
        files = sorted(folder.rglob("*.parquet")) if folder.is_dir() else []
        if files:
            import pyarrow.parquet as pq
            rows = []
            for f in files:
                names = [n for n in pq.read_schema(f).names
                         if n in ("episode_index", "length", "tasks") or n.startswith("videos/")]
                rows += pq.read_table(f, columns=names).to_pylist()
            return rows
        jsonl = self.root / "meta" / "episodes.jsonl"
        if jsonl.is_file():
            return [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
        return []

    def video(self, ep, cam):
        """(mp4 path, offset seconds inside that file, duration seconds) for one episode and camera."""
        if cam not in self.cams or ep not in self.episodes:
            raise KeyError("알 수 없는 에피소드/카메라")
        row = self.episodes[ep]
        template = self.info["video_path"]
        if self.v3:
            ci, fi = row[f"videos/{cam}/chunk_index"], row[f"videos/{cam}/file_index"]
            start, end = row[f"videos/{cam}/from_timestamp"], row[f"videos/{cam}/to_timestamp"]
            return self.root / template.format(video_key=cam, chunk_index=ci, file_index=fi), float(start), float(end) - float(start)
        chunk = ep // int(self.info.get("chunks_size", 1000))
        path = self.root / template.format(video_key=cam, episode_chunk=chunk, episode_index=ep)
        return path, 0.0, float(row["length"]) / self.fps

    def length(self, ep):
        row = self.episodes[ep]
        if row.get("length"):
            return int(row["length"])
        return max(1, int(round(self.video(ep, self.cams[0])[2] * self.fps)))

    def cam_index(self, cam):
        return self.cams.index(cam)

    def summary(self):
        eps = []
        for i in sorted(self.episodes):
            tasks = self.episodes[i].get("tasks") or []
            eps.append({"ep": i, "length": self.length(i), "task": tasks[0] if tasks else ""})
        return {"root": str(self.root), "fps": self.fps, "cams": self.cams, "top": self.top, "v3": self.v3,
                "version": self.info.get("codebase_version", "?"), "episodes": eps,
                "codecs": {c: self.info["features"][c].get("info", {}).get("video.codec", "?") for c in self.cams}}

    def file_jobs(self):
        """Every video file with the episodes it holds: [(cam, path, [(ep, from_ts, to_ts)])]."""
        files = OrderedDict()
        for ep in sorted(self.episodes):
            for cam in self.cams:
                path, start, dur = self.video(ep, cam)
                files.setdefault((cam, str(path)), []).append((ep, start, start + dur))
        return [(cam, path, sorted(spans, key=lambda x: x[1])) for (cam, path), spans in files.items()]


# ----------------------------------------------------------------------------- preview decoding

class FrameReader:
    """Decodes single frames for the preview; keeps the file open and decodes forward when frames are requested in
    order (playback), seeks otherwise."""

    def __init__(self, path):
        import av
        self.container = av.open(str(path))
        self.stream = self.container.streams.video[0]
        self.stream.thread_type = "AUTO"
        self.iter = None
        self.last = None  # (time, ndarray)
        self.cache = OrderedDict()
        self.lock = threading.Lock()

    def close(self):
        self.container.close()

    def get(self, t, fps):
        """RGB frame shown at time t (seconds in the file)."""
        key = int(round(t * fps))
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
            if self.last is None or not (self.last[0] < t + 0.5 / fps and t - self.last[0] < 2.0):
                self.container.seek(max(0, int((t - 0.5) / self.stream.time_base)), stream=self.stream, backward=True)
                self.iter = self.container.decode(self.stream)
                self.last = None
            frame = None
            for fr in self.iter:
                ft = float(fr.pts * self.stream.time_base) if fr.pts is not None else 0.0
                img = fr.to_ndarray(format="rgb24")
                self.last = (ft, img)
                self.cache[int(round(ft * fps))] = img
                while len(self.cache) > 90:
                    self.cache.popitem(last=False)
                if ft >= t - 0.5 / fps:
                    frame = img
                    break
            if frame is None:
                if self.last is None:
                    raise ValueError("프레임을 읽을 수 없습니다.")
                frame = self.last[1]
            return frame


class Readers:
    def __init__(self, limit=12):
        self.items = OrderedDict()
        self.limit = limit
        self.lock = threading.Lock()

    def get(self, path):
        with self.lock:
            if path in self.items:
                self.items.move_to_end(path)
                return self.items[path]
            reader = FrameReader(path)
            self.items[path] = reader
            while len(self.items) > self.limit:
                self.items.popitem(last=False)[1].close()
            return reader


def encode_jpeg(img, quality=3):
    """JPEG bytes through PyAV's mjpeg encoder (no Pillow/OpenCV needed). quality: 2 (best) .. 31."""
    import av
    h, w = img.shape[:2]
    ctx = av.CodecContext.create("mjpeg", "w")
    ctx.width, ctx.height = w, h
    ctx.pix_fmt = "yuvj444p"
    ctx.time_base = Fraction(1, 30)
    ctx.options = {"qmin": str(quality), "qmax": str(quality)}
    frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(img), format="rgb24").reformat(format="yuvj444p")
    data = b"".join(bytes(p) for p in ctx.encode(frame))
    data += b"".join(bytes(p) for p in ctx.encode(None))
    return data


# ----------------------------------------------------------------------------- export

def pick_encoder(source_codec, choice):
    import av
    name = ENCODERS.get(source_codec if choice == "same" else choice, "libx264")
    try:
        av.codec.Codec(name, "w")
    except Exception:  # encoder missing from this PyAV build
        name = "libx264"
    return name


def encoder_options(encoder, crf):
    if encoder == "libsvtav1":
        return {"g": "2", "crf": str(crf), "preset": "8"}
    if encoder == "libx265":
        return {"g": "2", "crf": str(crf), "x265-params": "log-level=error"}
    return {"g": "2", "crf": str(crf), "preset": "medium"}


_WORKER = {}


def _init_worker(queue, stop):
    _WORKER["queue"], _WORKER["stop"] = queue, stop
    os.environ.setdefault("SVT_LOG", "1")  # SVT-AV1: errors only


def transcode_file(task):
    """Decode one mp4, augment every frame with the episode's plan, encode to task['out']."""
    import av
    queue, stop = _WORKER.get("queue"), _WORKER.get("stop")
    cfg, fps, spans = task["cfg"], task["fps"], task["spans"]
    augment_frame = augment_torch.get_augmenter(task.get("device", "cpu"))
    store = None
    if task.get("mask_dir") and augment.uses_masks(cfg):
        from objects import MaskStore
        store = MaskStore(task["mask_dir"])
    mask_cache = {}

    def mask_for(ep, idx, shape):
        if store is None:
            return None
        if ep not in mask_cache:
            mask_cache.clear()  # spans are in order: keep one episode in memory
            mask_cache[ep] = store.load(task["cam"], ep)
        m = mask_cache[ep]
        if m is None or idx >= len(m) or m.shape[1:] != shape[:2]:
            return None
        return m[idx]

    tmp = Path(task["out"] + ".tmp.mp4")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    rate = Fraction(fps).limit_denominator(1001)
    done = 0
    with av.open(task["src"]) as src, av.open(str(tmp), "w") as dst:
        sin = src.streams.video[0]
        sin.thread_type = "AUTO"
        out = None
        last_pts = -1
        span_i = 0
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor
        threads = max(1, int(task.get("threads", 1)))
        pending = deque()  # (pts, future) in decode order; numpy releases the GIL, so threads augment in parallel

        def emit(item):
            nonlocal out, done
            pts, fut = item
            aug = fut.result()
            if out is None:
                out = dst.add_stream(task["encoder"], rate=rate)
                out.width, out.height = aug.shape[1], aug.shape[0]
                out.pix_fmt = "yuv420p"
                out.options = encoder_options(task["encoder"], task["crf"])
            vf = av.VideoFrame.from_ndarray(aug, format="rgb24")
            vf.pts = pts
            vf.time_base = 1 / rate
            for pkt in out.encode(vf):
                dst.mux(pkt)
            done += 1
            if queue is not None and done % 30 == 0:
                queue.put(("frames", 30))

        with ThreadPoolExecutor(max_workers=threads) as pool:
            for fr in src.decode(sin):
                if stop is not None and stop.is_set():
                    raise InterruptedError("stopped")
                t = float(fr.pts * sin.time_base) if fr.pts is not None else (last_pts + 1) / fps
                while span_i + 1 < len(spans) and t >= spans[span_i][2] - 0.5 / fps:
                    span_i += 1
                ep, start, _ = spans[span_i]
                idx = max(0, int(round((t - start) * fps)))
                pts = max(int(round(t * rate)), last_pts + 1)
                last_pts = pts
                img = fr.to_ndarray(format="rgb24")
                pending.append((pts, pool.submit(augment_frame, img, cfg, task["variant"], ep,
                                                  task["cam_idx"], idx, task["is_top"], mask_for(ep, idx, img.shape))))
                while len(pending) > 2 * threads:
                    emit(pending.popleft())
            while pending:
                emit(pending.popleft())
        if out is None:
            raise ValueError(f"프레임이 없습니다: {task['src']}")
        for pkt in out.encode(None):
            dst.mux(pkt)
    if queue is not None:
        queue.put(("frames", done % 30))
    os.replace(tmp, task["out"])
    return {"out": task["out"], "frames": done}


class Exporter:
    """Background export of N augmented copies of a dataset. State is polled by the GUI."""

    def __init__(self):
        self.state = {"running": False, "done": 0, "total": 0, "message": "", "error": None, "outputs": [], "started": 0}
        self.ctx = mp.get_context("spawn")
        self.stop_event = None

    def stop(self):
        if self.stop_event is not None:
            self.stop_event.set()

    def start(self, ds, cfg, out_root, variants, workers, codec, crf, top, overwrite=False, device="cpu", mask_dir=None):
        if self.state["running"]:
            raise ValueError("이미 저장 중입니다.")
        out_root = Path(out_root).expanduser().resolve()
        if out_root == ds.root or ds.root in out_root.parents:
            raise ValueError("출력 폴더는 원본 데이터셋 밖에 있어야 합니다.")
        names = [out_root / f"aug_{v:02d}" for v in range(variants)]
        existing = [str(p) for p in names if p.exists()]
        if existing and not overwrite:
            raise ValueError(f"이미 있는 폴더: {', '.join(existing)} (덮어쓰기를 켜거나 다른 폴더를 고르세요)")
        total = sum(ds.length(e) for e in ds.episodes) * len(ds.cams) * variants
        self.state = {"running": True, "done": 0, "total": total, "message": "준비 중", "error": None,
                      "outputs": [str(p) for p in names], "started": time.time()}
        self.state["device"] = device
        args = (ds, cfg, names, workers, codec, crf, top, device, str(mask_dir) if mask_dir else None)
        threading.Thread(target=self._run, args=args, daemon=True).start()

    def run_blocking(self, *args, quiet=False, **kw):
        self.start(*args, **kw)
        shown = None
        while self.state["running"]:
            time.sleep(1)
            s = self.state
            line = f"{s['done']}/{s['total']} frames  {s['message']}"
            if not quiet and line != shown:
                print("\r" + line.ljust(60), end="", flush=True)
                shown = line
        if not quiet:
            print()
        if self.state["error"]:
            raise RuntimeError(self.state["error"])

    def _run(self, ds, cfg, names, workers, codec, crf, top, device, mask_dir):
        queue, self.stop_event = self.ctx.Queue(), self.ctx.Event()
        stop_drain = threading.Event()

        def drain():
            while not stop_drain.is_set():
                try:
                    kind, n = queue.get(timeout=0.3)
                except Exception:
                    continue
                if kind == "frames":
                    self.state["done"] += n

        drainer = threading.Thread(target=drain, daemon=True)
        drainer.start()
        try:
            jobs = ds.file_jobs()
            codecs = {c: ds.info["features"][c].get("info", {}).get("video.codec", "h264") for c in ds.cams}
            enc = {c: pick_encoder(codecs[c], codec) for c in ds.cams}
            tasks = []
            for v, root in enumerate(names):
                partial = Path(str(root) + ".partial")
                if partial.exists():
                    shutil.rmtree(partial)
                self.state["message"] = f"메타데이터 복사: {root.name}"
                shutil.copytree(ds.root, partial, ignore=lambda d, names_: [n for n in names_ if Path(d) == ds.root
                                                                             and (n == "videos" or n.startswith("."))])
                for cam, path, spans in jobs:
                    rel = Path(path).relative_to(ds.root)
                    tasks.append({"src": path, "out": str(partial / rel), "cfg": cfg, "fps": ds.fps, "spans": spans,
                                  "variant": v, "cam_idx": ds.cam_index(cam), "is_top": cam == top,
                                  "encoder": enc[cam], "crf": crf, "device": device,
                                  "cam": cam, "mask_dir": mask_dir})
            self.state["message"] = "영상 증강/인코딩 중"
            for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                os.environ[var] = "1"  # inherited by the worker processes: one thread each, the pool uses the cores
            procs = max(1, min(workers, len(tasks)))
            threads = max(1, workers // procs)
            if device != "cpu":
                # GPU: decoding and encoding (CPU, sequential inside one file) are the limit, so one process per file
                # up to `workers`; each holds a CUDA context (~0.5 GB). Two threads overlap decode/encode with the GPU.
                threads = 2
            for t in tasks:  # few big files (LeRobot v3): spread the remaining cores as threads inside each file
                t["threads"] = threads
            from concurrent.futures import ProcessPoolExecutor, as_completed
            with ProcessPoolExecutor(max_workers=procs, mp_context=self.ctx,
                                     initializer=_init_worker, initargs=(queue, self.stop_event)) as pool:
                futures = [pool.submit(transcode_file, t) for t in tasks]
                for fut in as_completed(futures):
                    fut.result()
            for v, root in enumerate(names):
                partial = Path(str(root) + ".partial")
                self._finish_meta(ds, partial, cfg, v, enc, crf, top, device, mask_dir)
                if root.exists():
                    shutil.rmtree(root)
                os.replace(partial, root)
            self.state["message"] = "완료"
        except InterruptedError:
            self.state["message"], self.state["error"] = "중지됨", "사용자가 중지했습니다."
        except Exception as exc:  # surfaced in the GUI
            traceback.print_exc()
            self.state["message"], self.state["error"] = "실패", f"{type(exc).__name__}: {exc}"
        finally:
            stop_drain.set()
            drainer.join(timeout=2)
            self.state["running"] = False

    @staticmethod
    def _finish_meta(ds, root, cfg, variant, enc, crf, top, device, mask_dir=None):
        info_path = root / "meta" / "info.json"
        info = json.loads(info_path.read_text(encoding="utf-8"))
        names = {"libsvtav1": "av1", "libx264": "h264", "libx265": "hevc"}
        for cam in ds.cams:
            vinfo = info["features"][cam].setdefault("info", {})
            vinfo["video.codec"] = names.get(enc[cam], enc[cam])
            vinfo["video.pix_fmt"] = "yuv420p"
        tmp = info_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(info, indent=4, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, info_path)
        record = {"source": str(ds.root), "variant": variant, "config": cfg, "top_camera": top, "device": device,
                  "operations": augment.enabled_ops(cfg), "encoders": enc, "crf": crf,
                  "reference": "Learning to Fold (LeHome Challenge 2026), IliaLarchenko/lehome_solution",
                  "created": time.strftime("%Y-%m-%d %H:%M:%S")}
        if augment.uses_masks(cfg):
            from objects import MaskStore
            have = MaskStore(mask_dir).status(ds) if mask_dir else {c: [] for c in ds.cams}
            record["object_masks"] = {"dir": mask_dir, "episodes_with_mask": {c: len(v) for c, v in have.items()},
                                      "episodes": len(ds.episodes),
                                      "note": "episodes/cameras without a mask get no object colour/pattern change"}
        (root / "meta" / "augmentation.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
