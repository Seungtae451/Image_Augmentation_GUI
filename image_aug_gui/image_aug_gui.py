#!/usr/bin/env python3
"""Image Augmentation GUI for LeRobot datasets.

Applies the training-time image augmentations of "Learning to Fold: prizewinning solution at LeHome Challenge 2026"
(IliaLarchenko/lehome_solution) to the camera videos of a local LeRobot dataset: pick methods and parameters with a
side-by-side preview, then save augmented copies of the dataset (same meta/data, re-encoded videos).

Run:     bash scripts/run_gui.sh  [--dataset /path/to/lerobot_dataset]      -> http://127.0.0.1:7862/
Export:  python image_aug_gui.py --dataset D --out O --config cfg.json --variants 2 --export
Offline: serves on 127.0.0.1 only and never calls the network.
"""
import argparse
import json
import os
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import augment  # noqa: E402
import augment_torch  # noqa: E402
import objects  # noqa: E402
from dataset import Dataset, Exporter, Readers, encode_jpeg  # noqa: E402

LOCK = threading.RLock()
APP = {"ds": None, "cfg": dict(augment.PRESETS["sim"]), "top": None, "readers": Readers(), "job": Exporter(), "port": 0,
       "device": "cpu", "devices": [("cpu", "CPU (numpy)")], "store": None, "mask_dir": None,
       "tracker": objects.Tracker(), "maskjob": None}
APP["maskjob"] = objects.MaskJob(APP["tracker"])


def default_out(ds):
    return str(ds.root.parent / (ds.root.name + "_aug"))


def state():
    ds = APP["ds"]
    return {"dataset": ds.summary() if ds else None, "cfg": APP["cfg"], "top": APP["top"],
            "ops": augment.enabled_ops(APP["cfg"]), "presets": augment.PRESETS, "limits": augment.LIMITS,
            "job": APP["job"].state, "default_out": default_out(ds) if ds else "", "cpus": os.cpu_count() or 1,
            "device": APP["device"], "devices": APP["devices"], "masks": mask_state()}


def mask_state():
    ds, store = APP["ds"], APP["store"]
    return {"dir": str(store.root) if store else "", "have": store.status(ds) if ds and store else {},
            "models": APP["tracker"].info(), "job": APP["maskjob"].state, "needed": augment.uses_masks(APP["cfg"])}


def load(path):
    ds = Dataset(path)
    APP["ds"], APP["top"], APP["readers"] = ds, ds.top, Readers()
    APP["store"] = objects.MaskStore(APP["mask_dir"] or objects.default_mask_dir(ds.root))
    return state()


def frame_mask(ep, cam, i):
    store = APP["store"]
    masks = store.load(cam, ep) if store else None
    return masks[i] if masks is not None and i < len(masks) else None


def overlay(img, mask):
    """Object mask shown on the original: tinted inside, bright outline."""
    import numpy as np
    if mask is None or mask.shape != img.shape[:2]:
        return img
    out = img.astype(np.float32)
    out[mask] = out[mask] * 0.55 + np.array([255, 60, 200], np.float32) * 0.45
    edge = mask ^ (np.roll(mask, 1, 0) & np.roll(mask, -1, 0) & np.roll(mask, 1, 1) & np.roll(mask, -1, 1))
    edge &= mask
    out[edge] = (255, 255, 0)
    return out.astype(np.uint8)


def frame_jpeg(ep, cam, i, aug, variant, width, show_mask=False):
    ds = APP["ds"]
    path, offset, _ = ds.video(ep, cam)
    i = max(0, min(i, ds.length(ep) - 1))
    img = APP["readers"].get(str(path)).get(offset + i / ds.fps, ds.fps)
    if aug:
        mask = frame_mask(ep, cam, i) if augment.uses_masks(APP["cfg"]) else None
        img = augment_torch.get_augmenter(APP["device"])(img, APP["cfg"], variant, ep, ds.cam_index(cam), i, cam == APP["top"],
                                                         mask)
    elif show_mask:
        img = overlay(img, frame_mask(ep, cam, i))
    h, w = img.shape[:2]
    if width and w > width:
        nh = max(2, int(round(h * width / w)) // 2 * 2)
        img = (augment._resize(img.astype("float32"), nh, width).clip(0, 255) + 0.5).astype("uint8")
    return encode_jpeg(img)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def send(self, body, ctype, status=200):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def reply(self, data, status=200):
        self.send(json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8", status)

    def host_ok(self):
        # Blocks DNS rebinding: only requests addressed to loopback are served.
        return self.headers.get("Host", "").split(":")[0] in ("127.0.0.1", "localhost")

    def do_GET(self):
        if not self.host_ok():
            return self.reply({"error": "Forbidden"}, 403)
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path == "/":
                self.send((HERE / "page.html").read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/state":
                self.reply(state())
            elif url.path == "/api/job":
                self.reply(APP["job"].state)
            elif url.path == "/api/masks":
                self.reply(mask_state())
            elif url.path == "/api/frame":
                if APP["ds"] is None:
                    raise ValueError("데이터셋을 먼저 불러오세요.")
                body = frame_jpeg(int(q["ep"]), q["cam"], int(q.get("i", 0)), q.get("aug") == "1",
                                  int(q.get("v", 0)), int(q.get("w", 0)), q.get("mask") == "1")
                self.send(body, "image/jpeg")
            else:
                self.reply({"error": "Not found"}, 404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:  # noqa: BLE001 - shown in the page
            self.reply({"error": f"{type(exc).__name__}: {exc}"}, 400)

    def do_POST(self):
        if not self.host_ok() or self.headers.get("Content-Type", "").split(";")[0] != "application/json":
            return self.reply({"error": "Forbidden"}, 403)
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            path = urlparse(self.path).path
            with LOCK:
                if path == "/api/load":
                    return self.reply(load(req["path"]))
                if path == "/api/config":
                    APP["cfg"] = augment.clean_config(req.get("cfg", {}))
                    if req.get("top"):
                        if APP["ds"] and req["top"] not in APP["ds"].cams:
                            raise ValueError("알 수 없는 카메라")
                        APP["top"] = req["top"]
                    return self.reply({"cfg": APP["cfg"], "top": APP["top"], "ops": augment.enabled_ops(APP["cfg"])})
                if path == "/api/device":
                    if APP["job"].state["running"]:
                        raise ValueError("저장 중에는 장치를 바꿀 수 없습니다.")
                    if req.get("device") not in [d for d, _ in APP["devices"]]:
                        raise ValueError("알 수 없는 장치")
                    APP["device"] = req["device"]
                    return self.reply({"device": APP["device"]})
                if path == "/api/export":
                    ds = APP["ds"]
                    if ds is None:
                        raise ValueError("데이터셋을 먼저 불러오세요.")
                    variants = max(1, min(int(req.get("variants", 1)), 100))
                    workers = max(1, min(int(req.get("workers", 1)), os.cpu_count() or 1))
                    codec = req.get("codec", "same")
                    if codec not in ("same", "h264", "av1", "hevc"):
                        raise ValueError("codec")
                    crf = max(0, min(int(req.get("crf", 30)), 51))
                    out = (req.get("out") or "").strip() or default_out(ds)
                    APP["job"].start(ds, dict(APP["cfg"]), out, variants, workers, codec, crf, APP["top"],
                                     overwrite=bool(req.get("overwrite")), device=APP["device"],
                                     mask_dir=APP["store"].root if APP["store"] else None)
                    return self.reply(APP["job"].state)
                if path.startswith("/api/mask/"):
                    return self.reply(mask_post(path[len("/api/mask/"):], req))
                if path == "/api/stop":
                    APP["job"].stop()
                    return self.reply(APP["job"].state)
            self.reply({"error": "Not found"}, 404)
        except Exception as exc:  # noqa: BLE001 - shown in the page
            self.reply({"error": f"{type(exc).__name__}: {exc}"}, 400)


def mask_post(action, req):
    ds, store, job = APP["ds"], APP["store"], APP["maskjob"]
    if ds is None:
        raise ValueError("데이터셋을 먼저 불러오세요.")
    if action == "stop":
        job.stop()
    elif action == "delete":
        store.delete(req["cam"], int(req["ep"]))
    elif action in ("track", "batch"):
        text = (req.get("text") or "").strip()
        threshold = max(0.05, min(float(req.get("threshold", 0.35)), 0.95))
        if action == "track":
            cam, ep = req["cam"], int(req["ep"])
            if cam not in ds.cams or ep not in ds.episodes:
                raise ValueError("알 수 없는 카메라/에피소드")
            if text:
                prompt = {"text": text, "threshold": threshold, "frame": int(req.get("frame", 0))}
            else:
                pts = [[float(x), float(y), 1 if int(lab) else 0] for x, y, lab in req.get("points") or []]
                if not any(p[2] for p in pts):
                    raise ValueError("물체 위를 한 번 이상 클릭하세요 (Shift+클릭은 '여기는 아님').")
                prompt = {"points": pts, "norm": True, "frame": int(req.get("frame", 0))}
            job.start(ds, store, [(ep, cam)], prompt, overwrite=True)
        else:
            if not text:
                raise ValueError("찾을 물체 이름을 영어로 입력하세요 (예: cloth).")
            cams = [c for c in req.get("cams") or [] if c in ds.cams]
            if not cams:
                raise ValueError("카메라를 하나 이상 고르세요.")
            eps = sorted(ds.episodes) if req.get("episodes", "all") == "all" else [int(e) for e in req["episodes"]
                                                                                      if int(e) in ds.episodes]
            items = [(e, c) for e in eps for c in cams]
            job.start(ds, store, items, {"text": text, "threshold": threshold, "frame": 0},
                      overwrite=bool(req.get("overwrite")))
    else:
        raise ValueError("Not found")
    return mask_state()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", help="LeRobot dataset folder (can also be entered in the page)")
    parser.add_argument("--port", type=int, default=7862)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--export", action="store_true", help="save augmented copies without the GUI, then exit")
    parser.add_argument("--out", help="--export: output folder (default <dataset>_aug)")
    parser.add_argument("--config", help="--export: config JSON saved from the GUI, or a preset name: off / sim / real")
    parser.add_argument("--variants", type=int, default=1)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--codec", default="same", choices=["same", "h264", "av1", "hevc"])
    parser.add_argument("--crf", type=int, default=30)
    parser.add_argument("--top-camera", help="camera that gets the top-camera-only augmentations (default: guessed)")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--device", default="auto",
                        help="auto (GPU if PyTorch + CUDA work, else CPU) / cpu / cuda:0 / cuda:1 ... ; preview and export use it")
    parser.add_argument("--mask-dir", help="object masks folder (default <dataset>_masks next to the dataset)")
    parser.add_argument("--models-dir", help="SAM 2 / Grounding DINO model folders (default <repo>/models)")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        import selftest
        return selftest.run()
    if args.models_dir:
        APP["tracker"] = objects.Tracker(args.models_dir)
        APP["maskjob"] = objects.MaskJob(APP["tracker"])
    APP["mask_dir"] = args.mask_dir
    if args.export:
        if not args.dataset:
            parser.error("--export needs --dataset")
        ds = Dataset(args.dataset)
        raw = augment.PRESETS.get(args.config or "sim")
        if raw is None:
            raw = json.loads(Path(args.config).read_text(encoding="utf-8"))
            raw = raw.get("cfg", raw)
        cfg = augment.clean_config(raw)
        top = args.top_camera or ds.top
        print(f"{ds.root}: {len(ds.episodes)} episodes, cameras {ds.cams} (top: {top})")
        print("augmentations:", ", ".join(augment.enabled_ops(cfg)) or "none", "| mode:", cfg["mode"], "| seed:", cfg["seed"])
        device = augment_torch.resolve(args.device)
        print("device:", dict(augment_torch.devices()).get(device, device))
        mask_dir = Path(args.mask_dir) if args.mask_dir else objects.default_mask_dir(ds.root)
        if augment.uses_masks(cfg):
            have = objects.MaskStore(mask_dir).status(ds)
            print(f"object masks: {mask_dir}  " + ", ".join(f"{c}: {len(v)}/{len(ds.episodes)}" for c, v in have.items()))
        job = Exporter()
        job.run_blocking(ds, cfg, args.out or default_out(ds), args.variants, args.workers, args.codec, args.crf, top,
                         overwrite=args.overwrite, device=device, mask_dir=mask_dir)
        print("saved:", *job.state["outputs"], sep="\n  ")
        return None
    APP["devices"] = augment_torch.devices()
    APP["device"] = augment_torch.resolve(args.device)
    if args.dataset:
        load(args.dataset)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    APP["port"] = server.server_address[1]
    url = f"http://127.0.0.1:{APP['port']}/"
    print(f"Image Augmentation GUI: {url}  (loopback only)  device: {dict(APP['devices']).get(APP['device'])}")
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return None


if __name__ == "__main__":
    main()
