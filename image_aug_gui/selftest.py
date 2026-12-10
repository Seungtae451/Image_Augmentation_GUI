"""Self test: builds small fake LeRobot datasets (v3: episodes share one mp4; v2.1: one mp4 per episode), then checks
loading, preview decoding, augmentation determinism and the export (frame counts, timing, preview == export)."""
import json
import tempfile
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

import augment
import augment_torch
from dataset import Dataset, Exporter, FrameReader, encode_jpeg

FPS = 15
H, W = 96, 128


def marker(k):
    """Frame k has a patch whose grey level encodes k, so decoded frames can be identified."""
    return 20 + (k * 9) % 220


def make_frame(k, cam):
    y, x = np.mgrid[0:H, 0:W]
    img = np.stack([(x * 2) % 256, (y * 2 + 40 * cam) % 256, ((x + y) * 3 + k) % 256], -1).astype(np.uint8)
    img[8:40, 8:40] = marker(k)
    return img


def frame_id(img, n):
    m = img[16:32, 16:32].astype(float).mean()
    return int(np.argmin([abs(marker(k) - m) for k in range(n)]))


def write_mp4(path, frames, codec="libx264"):
    import av
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as c:
        s = c.add_stream(codec, rate=FPS)
        s.width, s.height, s.pix_fmt = W, H, "yuv420p"
        s.options = {"g": "2", "crf": "10"} if codec == "libx264" else {"g": "2", "crf": "20", "preset": "12"}
        for i, f in enumerate(frames):
            vf = av.VideoFrame.from_ndarray(f, format="rgb24")
            vf.pts = i
            vf.time_base = Fraction(1, FPS)
            for p in s.encode(vf):
                c.mux(p)
        for p in s.encode(None):
            c.mux(p)


CAMS = ["observation.images.top", "observation.images.left_wrist"]
LENGTHS = [20, 17, 25]


def features(codec):
    f = {c: {"dtype": "video", "shape": [H, W, 3], "names": ["height", "width", "channels"],
             "info": {"video.fps": FPS, "video.codec": codec, "video.pix_fmt": "yuv420p"}} for c in CAMS}
    f["observation.state"] = {"dtype": "float32", "shape": [6]}
    return f


def make_v3(root, codec="libx264"):
    import pyarrow as pa
    import pyarrow.parquet as pq
    info = {"codebase_version": "v3.0", "fps": FPS, "features": features("h264" if codec == "libx264" else "av1"),
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"}
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps(info))
    rows, start = [], 0
    for ep, n in enumerate(LENGTHS):
        row = {"episode_index": ep, "length": n, "tasks": ["fold"], "data/chunk_index": 0, "data/file_index": 0}
        for c in CAMS:
            row.update({f"videos/{c}/chunk_index": 0, f"videos/{c}/file_index": 0,
                        f"videos/{c}/from_timestamp": start / FPS, f"videos/{c}/to_timestamp": (start + n) / FPS})
        rows.append(row)
        start += n
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    (root / "data" / "chunk-000").mkdir(parents=True)
    pq.write_table(pa.table({"episode_index": np.repeat(np.arange(len(LENGTHS)), LENGTHS), "frame_index": np.concatenate([np.arange(n) for n in LENGTHS])}),
                   root / "data" / "chunk-000" / "file-000.parquet")
    for ci, c in enumerate(CAMS):
        write_mp4(root / "videos" / c / "chunk-000" / "file-000.mp4", [make_frame(k, ci) for k in range(sum(LENGTHS))], codec)


def make_v21(root):
    info = {"codebase_version": "v2.1", "fps": FPS, "features": features("h264"), "chunks_size": 1000,
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"}
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps(info))
    (root / "meta" / "episodes.jsonl").write_text("\n".join(json.dumps({"episode_index": e, "length": n, "tasks": ["fold"]})
                                                            for e, n in enumerate(LENGTHS)))
    for ep, n in enumerate(LENGTHS):
        for ci, c in enumerate(CAMS):
            write_mp4(root / "videos" / "chunk-000" / c / f"episode_{ep:06d}.mp4", [make_frame(k, ci) for k in range(n)])


def count_frames(path):
    import av
    with av.open(str(path)) as c:
        return [float(f.pts * c.streams.video[0].time_base) for f in c.decode(video=0)]


def check_dataset(root, label, device="cpu"):
    ds = Dataset(root)
    assert ds.cams == CAMS and ds.top == CAMS[0], (ds.cams, ds.top)
    assert [ds.length(e) for e in sorted(ds.episodes)] == LENGTHS
    # preview decoding: random access, forward playback, and frame identity inside each episode
    for ep in (2, 0, 1):
        path, off, dur = ds.video(ep, CAMS[0])
        assert abs(dur - LENGTHS[ep] / FPS) < 1e-6
        reader = FrameReader(path)
        base = sum(LENGTHS[:ep]) if ds.v3 else 0
        for i in (LENGTHS[ep] - 1, 0, 1, 2, 3, 7, 5):
            got = frame_id(reader.get(off + i / FPS, FPS), sum(LENGTHS))
            assert got == base + i, (label, ep, i, got)
        reader.close()
    cfg = augment.clean_config({**augment.PRESETS["real"], "seed": 7, "mode": "episode"})
    out = Path(tempfile.mkdtemp()) / "out"
    job = Exporter()
    job.run_blocking(ds, cfg, out, 2, 2, "same", 18, CAMS[0], quiet=True, device=device)
    assert job.state["error"] is None and job.state["done"] == job.state["total"], job.state
    for v in range(2):
        aug = Dataset(out / f"aug_{v:02d}")
        assert sorted(aug.episodes) == sorted(ds.episodes)
        rec = json.loads((out / f"aug_{v:02d}" / "meta" / "augmentation.json").read_text())
        assert rec["variant"] == v and rec["config"]["seed"] == 7
        for ep in sorted(ds.episodes):
            for c in CAMS:
                src, off, _ = ds.video(ep, c)
                dst, off2, _ = aug.video(ep, c)
                assert off == off2
                ts_src, ts_dst = count_frames(src), count_frames(dst)
                assert len(ts_src) == len(ts_dst) and np.allclose(ts_src, ts_dst, atol=0.5 / FPS), (label, len(ts_src), len(ts_dst))
        # the exported frame is the previewed frame (up to codec loss)
        ep, i = 1, 4
        path, off, _ = ds.video(ep, CAMS[0])
        r = FrameReader(path)
        preview = augment_torch.get_augmenter(device)(r.get(off + i / FPS, FPS), cfg, v, ep, 0, i, True)
        path2, off2, _ = aug.video(ep, CAMS[0])
        saved = FrameReader(path2).get(off2 + i / FPS, FPS)
        err = np.abs(preview.astype(float) - saved.astype(float)).mean()
        assert err < 6, (label, v, err)
    a = FrameReader(out / "aug_00" / Path(ds.video(1, CAMS[0])[0]).relative_to(ds.root)).get(ds.video(1, CAMS[0])[1], FPS)
    b = FrameReader(out / "aug_01" / Path(ds.video(1, CAMS[0])[0]).relative_to(ds.root)).get(ds.video(1, CAMS[0])[1], FPS)
    assert np.abs(a.astype(float) - b.astype(float)).mean() > 2, "variants should differ"
    print(f"  {label}: load, preview, export x2, frame timing, preview==export ok")


def check_augment():
    img = make_frame(3, 0)
    off = augment.clean_config(augment.PRESETS["off"])
    assert (augment.augment_frame(img, off, 0, 0, 0, 0, True) == img).all()
    for name in ("sim", "real"):
        cfg = augment.clean_config(augment.PRESETS[name])
        a = augment.augment_frame(img, cfg, 0, 1, 0, 5, True)
        assert (a == augment.augment_frame(img, cfg, 0, 1, 0, 5, True)).all(), "not deterministic"
        # episode mode: same draw on every frame of the episode (noise aside), new draw for another episode
        p1 = augment.make_plan(cfg, 0, 1, 0, 5, True, img.shape)
        p2 = augment.make_plan(cfg, 0, 1, 0, 9, True, img.shape)
        p3 = augment.make_plan(cfg, 0, 2, 0, 5, True, img.shape)
        assert repr(p1) == repr(p2) and repr(p1) != repr(p3)
        cfg["mode"] = "frame"
        assert repr(augment.make_plan(cfg, 0, 1, 0, 5, True, img.shape)) != repr(augment.make_plan(cfg, 0, 1, 0, 9, True, img.shape))
    # shared vs per-camera colour draw
    cfg = augment.clean_config({**augment.PRESETS["sim"], "per_camera_color": False})
    assert augment.make_plan(cfg, 0, 0, 0, 0, True, img.shape)["color"] == augment.make_plan(cfg, 0, 0, 1, 0, False, img.shape)["color"]
    # top-only ops stay on the top camera; dropout never hits it
    cfg = augment.clean_config({"top_crop_frac": 0.9, "top_rotate_deg": 5, "cam_dropout_prob": 1.0,
                                "motion_blur_max_len": 7, "motion_blur_prob": 1.0})
    top, wrist = augment.make_plan(cfg, 0, 0, 0, 0, True, img.shape), augment.make_plan(cfg, 0, 0, 1, 0, False, img.shape)
    assert top["geo"] and top["motion"] and not top["drop"]
    assert wrist["geo"] is None and wrist["motion"] is None and wrist["drop"]
    # every operation runs at full strength without errors and keeps shape/dtype
    big = augment.clean_config({k: (v[1] if k not in ("seed", "top_crop_frac", "jpeg_proxy_scale", "gauss_blur_sigma") else v[0])
                                for k, v in augment.LIMITS.items()})
    big.update(mode="frame", cam_dropout_prob=0.0)
    out = augment.augment_frame(img, big, 0, 0, 0, 0, True)
    assert out.shape == img.shape and out.dtype == np.uint8
    # zoom about the centre keeps the centre pixel
    p = augment.make_plan(off, 0, 0, 0, 0, True, img.shape)
    smooth = np.repeat(np.repeat(make_frame(0, 0)[::8, ::8], 8, 0), 8, 1)
    p["zoom"] = (1.5, 0.0, 0.0)
    z = augment.apply(smooth, p)
    assert np.abs(z[44, 60].astype(int) - smooth[44, 60]).max() <= 3 and np.abs(z[90, 120].astype(int) - smooth[90, 120]).max() > 0
    assert len(encode_jpeg(out)) > 100
    t = time.time()
    frame = (np.random.default_rng(0).random((480, 640, 3)) * 255).astype(np.uint8)
    real = augment.clean_config({**augment.PRESETS["real"], "mode": "frame"})
    for k in range(5):
        augment.augment_frame(frame, real, 0, 0, 0, k, True)
    print(f"  augment: identity, determinism, episode/frame modes, camera rules ok ({(time.time() - t) / 5 * 1000:.0f} ms per 640x480 frame, 'real' preset)")


def check_torch():
    """The torch path computes the same image as the numpy path (noise aside, which uses torch's generator)."""
    worst = 0
    for dev in ["torch-cpu"] + [d for d, _ in augment_torch.devices() if d.startswith("cuda")][:1]:
        aug = augment_torch.get_augmenter(dev)
        for name in ("sim", "real"):
            cfg = augment.clean_config({**augment.PRESETS[name], "additive_noise_std": 0.0, "cam_dropout_prob": 0.0,
                                        "mode": "frame", "hue": 0.05, "motion_blur_max_len": 9, "motion_blur_prob": 0.5,
                                        "jpeg_proxy_scale": 0.5, "jpeg_proxy_prob": 0.5})
            for k in range(12):
                img = make_frame(k, 0)
                a = augment.augment_frame(img, cfg, 0, 1, 0, k, True).astype(int)
                b = aug(img, cfg, 0, 1, 0, k, True).astype(int)
                worst = max(worst, np.abs(a - b).max())
        assert worst <= 2, (dev, worst)
        print(f"  torch ({dev}) == numpy within {worst} grey level(s)")


def check_objects(root, device="cpu"):
    """Object colour / pattern: only inside the mask, same draw on every camera, masks stored, used by the export."""
    import objects
    ds = Dataset(root)
    frame = make_frame(3, 0)
    mask = np.zeros((H, W), bool)
    mask[30:80, 40:110] = True
    for kind in ("obj_color_prob", "obj_pattern_prob"):
        cfg = augment.clean_config({**augment.PRESETS["off"], kind: 1.0, "obj_tint": 40, "obj_feather": 0, "seed": 3})
        assert augment.uses_masks(cfg)
        out = augment.augment_frame(frame, cfg, 0, 1, 0, 5, True, mask)
        assert np.array_equal(out[~mask], frame[~mask]), kind
        assert np.abs(out[mask].astype(float) - frame[mask]).mean() > 3, kind
        assert np.array_equal(out, augment.augment_frame(frame, cfg, 0, 1, 0, 5, True, mask)), "deterministic"
        assert np.array_equal(augment.augment_frame(frame, cfg, 0, 1, 0, 5, True, None), frame), "no mask -> unchanged"
        p0 = augment.make_plan(cfg, 0, 1, 0, 5, True, frame.shape)["obj"]
        p1 = augment.make_plan(cfg, 0, 1, 1, 5, False, frame.shape)["obj"]
        assert json.dumps(p0, default=float) == json.dumps(p1, default=float), "same object look in every camera"
        if device != "cpu":
            g = augment_torch.get_augmenter(device)(frame, cfg, 0, 1, 0, 5, True, mask)
            assert np.abs(g.astype(int) - out).max() <= 1, (device, kind)
    # mask store round trip
    tmp = Path(tempfile.mkdtemp())
    store = objects.MaskStore(tmp / "masks")
    m = np.zeros((LENGTHS[1], H, W), bool)
    m[:, 30:80, 40:110] = True
    store.save(CAMS[0], 1, m, {"points": [[0.5, 0.5, 1]]})
    assert np.array_equal(store.load(CAMS[0], 1), m) and store.prompt(CAMS[0], 1)["points"]
    assert store.status(ds) == {CAMS[0]: [1], CAMS[1]: []}
    # tracking logic (forward from the prompted frame, then backward) with a stand-in for the SAM 2 model
    tr = objects.Tracker(tmp / "no_models")
    seen = []

    def fake_stream(frames, order, points, labels, box, stop, progress):
        seen.append((order[0], len(order), box))
        out = {}
        for i in order:
            out[i] = np.full(frames[0].shape[:2], i == order[0])
            if progress:
                progress(1)
        return out
    tr._stream = fake_stream
    tr.detect = lambda f, text, thr: ([1.0, 2.0, 30.0, 40.0], 0.9) if f[0, 0, 0] == 7 else (None, 0.0)
    frames = [np.zeros((H, W, 3), np.uint8) for _ in range(12)]
    frames[4][0, 0, 0] = 7
    count = []
    masks, used = tr.track(frames, {"text": "cloth"}, progress=count.append)
    assert masks.shape == (12, H, W) and used["frame"] == 4 and used["box"] == [1.0, 2.0, 30.0, 40.0], used
    assert seen == [(4, 8, used["box"]), (4, 5, used["box"])] and sum(count) == 12, (seen, sum(count))
    assert masks[4].all() and not masks[3].any()
    masks, used = tr.track(frames, {"points": [[0.5, 0.25, 1]], "norm": True, "frame": 0})
    assert used["frame"] == 0 and len(seen) == 3
    # export: masked episode/camera changes inside the mask only, others stay as the plain augmentation
    cfg = augment.clean_config({**augment.PRESETS["off"], "obj_color_prob": 1.0, "obj_tint": 40, "obj_hue_deg": 180,
                                "obj_feather": 0, "seed": 5})
    job = Exporter()
    job.run_blocking(ds, cfg, tmp / "out", 1, 2, "same", 10, CAMS[0], quiet=True, device=device, mask_dir=store.root)
    assert job.state["error"] is None, job.state
    rec = json.loads((tmp / "out" / "aug_00" / "meta" / "augmentation.json").read_text())
    assert rec["object_masks"]["episodes_with_mask"] == {CAMS[0]: 1, CAMS[1]: 0}, rec
    aug = Dataset(tmp / "out" / "aug_00")
    for ep, cam, changed in ((1, CAMS[0], True), (0, CAMS[0], False), (1, CAMS[1], False)):
        src, off, _ = ds.video(ep, cam)
        dst, off2, _ = aug.video(ep, cam)
        a = FrameReader(src).get(off + 4 / FPS, FPS).astype(float)
        b = FrameReader(dst).get(off2 + 4 / FPS, FPS).astype(float)
        inside, outside = np.abs(a - b)[30:80, 40:110].mean(), np.abs(a - b)[:, :30].mean()
        assert outside < 4, (ep, cam, outside)
        assert (inside > 8) == changed, (ep, cam, inside)
    print(f"  object colour/pattern: inside mask only, same in every camera, mask store, tracking order, export ok ({device})")


def run():
    print("selftest")
    check_augment()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        make_v3(tmp / "v3")
        check_dataset(tmp / "v3", "LeRobot v3 (h264)")
        make_v21(tmp / "v21")
        check_dataset(tmp / "v21", "LeRobot v2.1 (h264)")
        make_v3(tmp / "v3av1", codec="libsvtav1")
        check_dataset(tmp / "v3av1", "LeRobot v3 (AV1)")
        check_objects(tmp / "v3")
        if augment_torch.torch_available():
            check_torch()
            gpu = [d for d, _ in augment_torch.devices() if d.startswith("cuda")]
            for dev in (gpu[:1] or ["torch-cpu"]):
                check_dataset(tmp / "v3", f"LeRobot v3 (h264) on {dev}", device=dev)
                check_objects(tmp / "v3", device=dev)
        else:
            print("  PyTorch not installed: GPU path skipped (CPU path only)")
    print("selftest passed")
