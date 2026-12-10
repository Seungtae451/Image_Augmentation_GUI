"""Object masks for object-level colour / pattern augmentation.

- MaskStore: one compressed file per (camera, episode) with a boolean mask for every frame, kept next to the dataset
  in `<dataset>_masks/` (the dataset itself is never written).
- Tracker: SAM 2.1 video tracking (transformers Sam2VideoModel, streaming, so memory does not grow with the video) from
  clicked points on any frame, or from a text prompt through Grounding DINO (box on the first frame where it is found).
  Tracks forward and backward from the prompted frame. Models load only from local folders (models/...), never the net.
- MaskJob: background job over many episodes / cameras for the GUI.

Needs torch, torchvision, transformers, pillow (installed by setup.sh with PyTorch) and the model folders
(scripts/download_models.sh, or copied from another PC).
"""
import json
import os
import threading
import time
import traceback
from collections import OrderedDict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODELS_DIR = HERE.parent / "models"
SAM_NAMES = ("sam2.1-hiera-small", "sam2.1-hiera-tiny", "sam2.1-hiera-base-plus", "sam2.1-hiera-large")
DETECTOR_NAMES = ("grounding-dino-tiny", "grounding-dino-base")


def default_mask_dir(ds_root):
    ds_root = Path(ds_root)
    return ds_root.parent / (ds_root.name + "_masks")


def _safe(cam):
    return cam.replace("/", "_")


class MaskStore:
    def __init__(self, root):
        self.root = Path(root)
        self.cache = OrderedDict()
        self.lock = threading.Lock()

    def path(self, cam, ep):
        return self.root / _safe(cam) / f"episode_{int(ep):06d}.npz"

    def exists(self, cam, ep):
        return self.path(cam, ep).is_file()

    def save(self, cam, ep, masks, prompt):
        masks = np.asarray(masks, dtype=bool)
        p = self.path(cam, ep)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, packed=np.packbits(masks, axis=-1), shape=np.array(masks.shape),
                            prompt=np.array(json.dumps(prompt)))
        os.replace(tmp, p)

    def delete(self, cam, ep):
        p = self.path(cam, ep)
        if p.is_file():
            p.unlink()

    def load(self, cam, ep):
        """(N, H, W) bool or None."""
        p = self.path(cam, ep)
        try:
            key = (cam, int(ep), p.stat().st_mtime_ns)  # mtime: a mask remade by another process is re-read
        except FileNotFoundError:
            return None
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
        with np.load(p) as z:
            n, h, w = (int(x) for x in z["shape"])
            masks = np.unpackbits(z["packed"], axis=-1, count=w).astype(bool).reshape(n, h, w)
        with self.lock:
            self.cache[key] = masks
            while len(self.cache) > 4:
                self.cache.popitem(last=False)
        return masks

    def prompt(self, cam, ep):
        p = self.path(cam, ep)
        if not p.is_file():
            return None
        with np.load(p) as z:
            return json.loads(str(z["prompt"]))

    def status(self, ds):
        """{cam: [episodes with masks]}"""
        out = {}
        for cam in ds.cams:
            folder = self.root / _safe(cam)
            have = set()
            if folder.is_dir():
                for f in folder.glob("episode_*.npz"):
                    try:
                        have.add(int(f.stem.split("_")[1]))
                    except ValueError:
                        pass
            out[cam] = sorted(e for e in have if e in ds.episodes)
        return out


def find_models(models_dir=MODELS_DIR):
    models_dir = Path(models_dir)
    sam = next((models_dir / n for n in SAM_NAMES if (models_dir / n / "config.json").is_file()), None)
    det = next((models_dir / n for n in DETECTOR_NAMES if (models_dir / n / "config.json").is_file()), None)
    return sam, det


def deps_ok():
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
        import transformers
        from transformers import Sam2VideoModel  # noqa: F401
        return True, f"transformers {transformers.__version__}"
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"


def episode_frames(ds, ep, cam):
    """All RGB frames of one episode and camera, in order (uint8 arrays)."""
    import av
    path, start, dur = ds.video(ep, cam)
    n = ds.length(ep)
    frames = []
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        c.seek(max(0, int((start - 0.5) / s.time_base)), stream=s, backward=True)
        for fr in c.decode(s):
            t = float(fr.pts * s.time_base) if fr.pts is not None else 0.0
            if t < start - 0.5 / ds.fps:
                continue
            if t >= start + dur - 0.5 / ds.fps or len(frames) >= n:
                break
            frames.append(fr.to_ndarray(format="rgb24"))
    if not frames:
        raise ValueError(f"에피소드 {ep} ({cam}) 프레임을 읽지 못했습니다.")
    while len(frames) < n:  # a short file: repeat the last frame so indices stay valid
        frames.append(frames[-1])
    return frames


class Tracker:
    """Loads SAM 2 (+ Grounding DINO for text prompts) lazily from local folders."""

    def __init__(self, models_dir=MODELS_DIR, device=None):
        self.models_dir = Path(models_dir)
        self.device = device
        self.sam = self.sam_proc = self.det = self.det_proc = None
        self.lock = threading.Lock()

    def info(self):
        ok, msg = deps_ok()
        sam, det = find_models(self.models_dir)
        return {"deps": ok, "deps_msg": msg, "sam": sam.name if sam else None, "detector": det.name if det else None,
                "models_dir": str(self.models_dir), "loaded": self.sam is not None}

    def _dev(self):
        import torch
        if self.device and self.device != "cpu":
            return self.device
        if self.device == "cpu":
            return "cpu"
        return "cuda:0" if torch.cuda.is_available() else "cpu"

    def load_sam(self):
        if self.sam is None:
            ok, msg = deps_ok()
            if not ok:
                raise RuntimeError(f"SAM 2 패키지가 없습니다 ({msg}). GPU PC에서 bash scripts/setup.sh 를 다시 실행하세요.")
            sam, _ = find_models(self.models_dir)
            if sam is None:
                raise RuntimeError(f"SAM 2 모델이 없습니다: {self.models_dir}/sam2.1-hiera-small. bash scripts/download_models.sh")
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            from transformers import Sam2VideoModel, Sam2VideoProcessor
            self.sam = Sam2VideoModel.from_pretrained(str(sam), local_files_only=True).to(self._dev()).eval()
            self.sam_proc = Sam2VideoProcessor.from_pretrained(str(sam), local_files_only=True)
        return self.sam, self.sam_proc

    def load_detector(self):
        if self.det is None:
            _, det = find_models(self.models_dir)
            if det is None:
                raise RuntimeError(f"텍스트 검출 모델이 없습니다: {self.models_dir}/grounding-dino-tiny. bash scripts/download_models.sh")
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
            self.det = AutoModelForZeroShotObjectDetection.from_pretrained(str(det), local_files_only=True).to(self._dev()).eval()
            self.det_proc = AutoProcessor.from_pretrained(str(det), local_files_only=True)
        return self.det, self.det_proc

    def detect(self, frame, text, threshold=0.35):
        """Best box [x0, y0, x1, y1] for the text in one frame, or None."""
        import torch
        model, proc = self.load_detector()
        label = text.strip().lower()
        if not label.endswith("."):
            label += "."
        inputs = proc(images=frame, text=label, return_tensors="pt").to(self._dev())
        with torch.inference_mode():
            out = model(**inputs)
        res = proc.post_process_grounded_object_detection(out, inputs.input_ids, threshold=threshold, text_threshold=threshold,
                                                          target_sizes=[frame.shape[:2]])[0]
        if len(res["scores"]) == 0:
            return None, 0.0
        i = int(res["scores"].argmax())
        return [float(v) for v in res["boxes"][i].tolist()], float(res["scores"][i])

    def _stream(self, frames, order, points=None, labels=None, box=None, stop=None, progress=None):
        """Track through frames[order[0]], frames[order[1]], ... with the prompt on the first of them."""
        import torch
        model, proc = self.load_sam()
        dev = self._dev()
        sess = proc.init_video_session(inference_device=dev, video_storage_device="cpu", dtype=torch.float32)
        out = {}
        for k, idx in enumerate(order):
            if stop is not None and stop():
                raise InterruptedError("stopped")
            inp = proc(images=frames[idx], device=dev, return_tensors="pt")
            if k == 0:
                kw = {"input_boxes": [[box]]} if box is not None else {"input_points": [[points]], "input_labels": [[labels]]}
                proc.add_inputs_to_inference_session(inference_session=sess, frame_idx=0, obj_ids=1,
                                                     original_size=inp.original_sizes[0], **kw)
            with torch.inference_mode():
                res = model(inference_session=sess, frame=inp.pixel_values[0].to(dev))
            m = proc.post_process_masks([res.pred_masks], original_sizes=inp.original_sizes, binarize=True)[0]
            out[idx] = m[0, 0].cpu().numpy().astype(bool)
            if progress:
                progress(1)
        return out

    def track(self, frames, prompt, stop=None, progress=None):
        """masks (N, H, W) bool for the episode. prompt: {"frame": k, "points": [[x, y, 1|0], ...], "norm": bool} or
        {"text": "cloth", "threshold": 0.35}."""
        with self.lock:
            n = len(frames)
            box = points = labels = None
            k = int(prompt.get("frame", 0))
            if prompt.get("text"):
                found = None
                for cand in [k] + [i for i in range(0, n, max(1, n // 10)) if i != k]:
                    b, score = self.detect(frames[cand], prompt["text"], float(prompt.get("threshold", 0.35)))
                    if b is not None:
                        found = (cand, b, score)
                        break
                if found is None:
                    raise LookupError(f"'{prompt['text']}' 을(를) 찾지 못했습니다.")
                k, box, score = found
                prompt = {**prompt, "frame": k, "box": box, "score": round(score, 3)}
            else:
                pts = prompt.get("points") or []
                if not pts:
                    raise ValueError("클릭한 점이 없습니다.")
                H, W = frames[0].shape[:2]
                sx, sy = (W, H) if prompt.get("norm") else (1.0, 1.0)  # GUI sends 0..1 image coordinates
                points = [[float(p[0]) * sx, float(p[1]) * sy] for p in pts]
                labels = [int(p[2]) if len(p) > 2 else 1 for p in pts]
            k = max(0, min(k, n - 1))
            masks = self._stream(frames, list(range(k, n)), points, labels, box, stop, progress)
            if k > 0:
                first = [True]

                def back_progress(n):  # frame k is counted once (forward pass)
                    if first[0]:
                        first[0] = False
                    elif progress:
                        progress(n)
                back = self._stream(frames, list(range(k, -1, -1)), points, labels, box, stop, back_progress)
                back.pop(k, None)
                masks.update(back)
            arr = np.stack([masks[i] for i in range(n)])
            return arr, prompt


class MaskJob:
    """Mask making in the background (one at a time, GPU)."""

    def __init__(self, tracker):
        self.tracker = tracker
        self.state = {"running": False, "done": 0, "total": 0, "current": "", "message": "", "error": None,
                      "failed": [], "made": 0}
        self._stop = False

    def stop(self):
        self._stop = True

    def start(self, ds, store, items, prompt, overwrite):
        """items: [(ep, cam)]"""
        if self.state["running"]:
            raise ValueError("마스크를 만드는 중입니다.")
        todo = [(e, c) for e, c in items if overwrite or not store.exists(c, e)]
        frames_total = sum(ds.length(e) for e, _ in todo)
        self._stop = False
        self.state = {"running": True, "done": 0, "total": frames_total, "current": "", "message": "모델 불러오는 중",
                      "error": None, "failed": [], "made": 0, "items": len(todo), "started": time.time()}
        threading.Thread(target=self._run, args=(ds, store, todo, prompt), daemon=True).start()

    def _run(self, ds, store, todo, prompt):
        try:
            self.tracker.load_sam()
            if prompt.get("text"):
                self.tracker.load_detector()
            for ep, cam in todo:
                if self._stop:
                    raise InterruptedError
                self.state["current"] = f"에피소드 {ep} · {cam}"
                self.state["message"] = "추적 중"
                try:
                    frames = episode_frames(ds, ep, cam)
                    masks, used = self.tracker.track(frames, prompt, stop=lambda: self._stop,
                                                     progress=lambda n: self.state.__setitem__("done", self.state["done"] + n))
                    store.save(cam, ep, masks, used)
                    self.state["made"] += 1
                except LookupError as exc:
                    self.state["failed"].append(f"{ep} {cam}: {exc}")
                    self.state["done"] += ds.length(ep)
            self.state["message"] = "완료"
        except InterruptedError:
            self.state["message"], self.state["error"] = "중지됨", "사용자가 중지했습니다."
        except Exception as exc:  # noqa: BLE001 - shown in the page
            traceback.print_exc()
            self.state["message"], self.state["error"] = "실패", f"{type(exc).__name__}: {exc}"
        finally:
            self.state["running"] = False
            self.state["current"] = ""
