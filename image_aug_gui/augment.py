"""Image augmentations of "Learning to Fold" (LeHome Challenge 2026, IliaLarchenko/lehome_solution), numpy only.

Reference: lehome_solution/src/lehome_solution/models/observation.py (preprocess_observation) and
models/train_aug_config.py. Same operations, same order, same parameter meaning:

  1. crop + rotate           (top camera; all cameras if geo_all_cameras)       augmax RandomCrop+Resize, Rotate
  2. zoom + translate        (all cameras)                                      jax.image.scale_and_translate
  3. color jitter            brightness / contrast / saturation / hue, p=0.5    augmax.ColorJitter (HSV)
     gaussian blur           sigma, prob                                        augmax.GaussianBlur
  4. gamma                   gamma ~ U(1-r, 1+r)
  5. per-channel gain        gain_c ~ U(1-r, 1+r)
  6. additive noise          N(0, std), fresh every frame
  7. motion blur             (top camera only) random angle, length U(1, max_len), prob
  8. JPEG proxy              bilinear down/up-sample roundtrip, prob
  9. cutout                  one grey rectangle, area U(0, max_area), aspect U(0.3, 3), prob
 10. camera dropout          (never the top camera) whole image grey, prob

The model trained on 224x224 images, so pixel-sized parameters (translate_px, blur sigma, motion blur length) are
given in 224-pixel units and scaled to the video's resolution (longest side / 224), which keeps the look the same.
Geometric warps fill the border with black, as augmax and jax do.

Every random draw comes from a seed derived from (seed, variant, episode, camera[, frame]), so the preview shows
exactly what the export writes.
"""
import numpy as np

REF_SIZE = 224.0

# Field -> (default "off" value). Order matches the reference config.
OFF = {
    "brightness": 0.0, "contrast": 0.0, "saturation": 0.0, "hue": 0.0, "color_prob": 0.5, "per_camera_color": False,
    "gamma_range": 0.0, "per_channel_gain": 0.0,
    "gauss_blur_sigma": 1.0, "gauss_blur_prob": 0.0,
    "additive_noise_std": 0.0,
    "zoom_range": 0.0, "translate_px": 0.0,
    "top_crop_frac": 1.0, "top_rotate_deg": 0.0, "geo_all_cameras": False,
    "motion_blur_max_len": 0, "motion_blur_prob": 0.0,
    "jpeg_proxy_scale": 1.0, "jpeg_proxy_prob": 0.0,
    "cutout_prob": 0.0, "cutout_max_area": 0.0,
    "cam_dropout_prob": 0.0,
    # Object colour / pattern (needs object masks, see objects.py). Paper: LAB colour remap and texture-pattern swap,
    # p=0.4 in the light regime, 0.8 aggressive (done inside the simulator there; here on the video with SAM 2 masks).
    "obj_color_prob": 0.0, "obj_hue_deg": 180.0, "obj_chroma_range": 0.3, "obj_light_range": 0.15, "obj_tint": 20.0,
    "obj_pattern_prob": 0.0, "obj_pattern_scale": 12.0, "obj_feather": 1.0,
    # GUI-only fields
    "mode": "episode",   # "episode": one draw per episode and camera (steady video); "frame": new draw every frame (as in training)
    "seed": 0,
}

PRESETS = {
    "off": dict(OFF),
    # TrainAugmentationConfig defaults: the "light" augmentation that was always on in the sim rounds.
    "sim": {**OFF, "brightness": 0.3, "contrast": 0.4, "saturation": 0.5, "hue": 0.0,
            "gauss_blur_sigma": 1.0, "gauss_blur_prob": 0.5, "top_crop_frac": 0.95, "top_rotate_deg": 5.0},
    # configs/train_real_bc.yaml: the "very aggressive" real-robot (sim-to-real) augmentation.
    "real": {**OFF, "brightness": 0.25, "contrast": 0.30, "saturation": 0.30, "hue": 0.03, "per_camera_color": True,
             "per_channel_gain": 0.10, "gamma_range": 0.10, "gauss_blur_sigma": 0.8, "gauss_blur_prob": 0.30,
             "additive_noise_std": 0.012, "top_crop_frac": 0.92, "top_rotate_deg": 3.0, "geo_all_cameras": True,
             "zoom_range": 0.05, "translate_px": 10.0, "cutout_prob": 0.30, "cutout_max_area": 0.10,
             "cam_dropout_prob": 0.05},
}

LIMITS = {  # (min, max) accepted from the GUI / config files
    "brightness": (0, 0.95), "contrast": (0, 0.95), "saturation": (0, 0.95), "hue": (0, 0.5), "color_prob": (0, 1),
    "gamma_range": (0, 0.9), "per_channel_gain": (0, 0.9), "gauss_blur_sigma": (0.1, 10), "gauss_blur_prob": (0, 1),
    "additive_noise_std": (0, 0.5), "zoom_range": (0, 0.5), "translate_px": (0, 60), "top_crop_frac": (0.5, 1),
    "top_rotate_deg": (0, 45), "motion_blur_max_len": (0, 31), "motion_blur_prob": (0, 1),
    "jpeg_proxy_scale": (0.1, 1), "jpeg_proxy_prob": (0, 1), "cutout_prob": (0, 1), "cutout_max_area": (0, 0.9),
    "cam_dropout_prob": (0, 1), "seed": (0, 2**31 - 1),
    "obj_color_prob": (0, 1), "obj_hue_deg": (0, 180), "obj_chroma_range": (0, 0.9), "obj_light_range": (0, 0.5),
    "obj_tint": (0, 60), "obj_pattern_prob": (0, 1), "obj_pattern_scale": (2, 80), "obj_feather": (0, 5),
}


def clean_config(raw):
    """Validated config: unknown keys dropped, numbers clamped, missing keys filled from OFF."""
    cfg = dict(OFF)
    for key, default in OFF.items():
        if key not in raw:
            continue
        val = raw[key]
        if isinstance(default, bool):
            cfg[key] = bool(val)
        elif key == "mode":
            if val not in ("episode", "frame"):
                raise ValueError("mode must be 'episode' or 'frame'")
            cfg[key] = val
        else:
            num = int(val) if isinstance(default, int) else float(val)
            if num != num:
                raise ValueError(f"{key} is not a number")
            lo, hi = LIMITS[key]
            cfg[key] = type(num)(min(max(num, lo), hi))
    return cfg


def enabled_ops(cfg):
    ops = []
    if cfg["top_crop_frac"] < 1 or cfg["top_rotate_deg"] > 0:
        ops.append("crop/rotate")
    if cfg["zoom_range"] > 0 or cfg["translate_px"] > 0:
        ops.append("zoom/translate")
    if cfg["brightness"] > 0 or cfg["contrast"] > 0 or cfg["saturation"] > 0 or cfg["hue"] > 0:
        ops.append("color jitter")
    for key, name in (("gauss_blur_prob", "blur"), ("gamma_range", "gamma"), ("per_channel_gain", "gain"),
                      ("additive_noise_std", "noise"), ("cutout_prob", "cutout"), ("cam_dropout_prob", "camera dropout")):
        if cfg[key] > 0:
            ops.append(name)
    if cfg["motion_blur_max_len"] > 0 and cfg["motion_blur_prob"] > 0:
        ops.append("motion blur")
    if cfg["jpeg_proxy_scale"] < 1 and cfg["jpeg_proxy_prob"] > 0:
        ops.append("jpeg proxy")
    if cfg["obj_color_prob"] > 0:
        ops.append("object color")
    if cfg["obj_pattern_prob"] > 0:
        ops.append("object pattern")
    return ops


def uses_masks(cfg):
    return cfg["obj_color_prob"] > 0 or cfg["obj_pattern_prob"] > 0


# ----------------------------------------------------------------------------- random plans

def _rng(*key):
    return np.random.default_rng(np.random.SeedSequence([int(k) & 0xFFFFFFFF for k in key]))


def plan_key(cfg, variant, ep, cam_idx, frame):
    """Key of the draw for this frame: per-episode mode ignores the frame index."""
    return (cfg["seed"], variant, ep, cam_idx, frame if cfg["mode"] == "frame" else -1)


def make_plan(cfg, variant, ep, cam_idx, frame, is_top, shape):
    """All random choices for one image (everything except the per-frame sensor noise)."""
    seed, variant, ep, cam_idx, fr = plan_key(cfg, variant, ep, cam_idx, frame)
    H, W = shape[:2]
    s = max(H, W) / REF_SIZE
    r = _rng(seed, variant, ep, cam_idx, fr, 1)
    # shared colour draw across cameras unless per_camera_color
    rc = _rng(seed, variant, ep, cam_idx if cfg["per_camera_color"] else 9999, fr, 2)
    p = {"is_top": is_top}

    # 1+2: geometry -> one 2x3 matrix (output pixel -> input pixel) applied with a single bilinear warp.
    geo = (cfg["top_crop_frac"] < 1 or cfg["top_rotate_deg"] > 0) and (is_top or cfg["geo_all_cameras"])
    zt = cfg["zoom_range"] > 0 or cfg["translate_px"] > 0
    crop = (1.0, 0.0, 0.0, 0.0)
    if geo:
        f = cfg["top_crop_frac"]
        cw, ch = int(W * f), int(H * f)
        dx = r.uniform(-(W - cw) / 2, (W - cw) / 2) if cw < W else 0.0
        dy = r.uniform(-(H - ch) / 2, (H - ch) / 2) if ch < H else 0.0
        theta = np.radians(r.uniform(-cfg["top_rotate_deg"], cfg["top_rotate_deg"])) if cfg["top_rotate_deg"] > 0 else 0.0
        crop = (cw / W, dx, dy, theta)
    zoom = (1.0, 0.0, 0.0)
    if zt:
        sc = r.uniform(1 - cfg["zoom_range"], 1 + cfg["zoom_range"]) if cfg["zoom_range"] > 0 else 1.0
        t = cfg["translate_px"] * s
        tx, ty = (r.uniform(-t, t), r.uniform(-t, t)) if t > 0 else (0.0, 0.0)
        zoom = (sc, tx, ty)
    p["geo"], p["zoom"] = (crop if geo else None), (zoom if zt else None)

    # 3: colour jitter (augmax order: brightness, contrast, hue, saturation; one apply-coin for the whole jitter)
    amounts = {}
    for op in ("brightness", "contrast", "hue", "saturation"):
        if cfg[op] > 0:
            amounts[op] = rc.uniform(-cfg[op], cfg[op])
    p["color"] = amounts if amounts and rc.random() < cfg["color_prob"] else None
    p["blur"] = cfg["gauss_blur_sigma"] * s if cfg["gauss_blur_prob"] > 0 and r.random() < cfg["gauss_blur_prob"] else None
    p["gamma"] = r.uniform(1 - cfg["gamma_range"], 1 + cfg["gamma_range"]) if cfg["gamma_range"] > 0 else None
    g = cfg["per_channel_gain"]
    p["gain"] = (1 + r.uniform(-g, g, 3)).astype(np.float32) if g > 0 else None
    p["noise"] = cfg["additive_noise_std"] if cfg["additive_noise_std"] > 0 else None
    p["motion"] = None
    if is_top and cfg["motion_blur_max_len"] > 0 and cfg["motion_blur_prob"] > 0:
        angle, length = r.uniform(0, np.pi), r.uniform(1, cfg["motion_blur_max_len"])
        if r.random() < cfg["motion_blur_prob"]:
            p["motion"] = (angle, length * s, int(round(cfg["motion_blur_max_len"] * s)) | 1)
    p["jpeg"] = (cfg["jpeg_proxy_scale"] if cfg["jpeg_proxy_scale"] < 1 and cfg["jpeg_proxy_prob"] > 0
                 and r.random() < cfg["jpeg_proxy_prob"] else None)
    p["cutout"] = None
    if cfg["cutout_prob"] > 0 and cfg["cutout_max_area"] > 0 and r.random() < cfg["cutout_prob"]:
        area = r.uniform(0, cfg["cutout_max_area"]) * H * W
        aspect = r.uniform(0.3, 3.0)
        h, w = np.sqrt(area * aspect), np.sqrt(area / aspect)
        cy, cx = r.uniform(0, H), r.uniform(0, W)
        p["cutout"] = (cy - h / 2, cy + h / 2, cx - w / 2, cx + w / 2)
    p["drop"] = (not is_top) and cfg["cam_dropout_prob"] > 0 and r.random() < cfg["cam_dropout_prob"]
    p["obj"] = _object_plan(cfg, seed, variant, ep, fr, s)
    return p


def _object_plan(cfg, seed, variant, ep, fr, s):
    """Object recolour / pattern draw. Shared by all cameras (the same object gets the same new look in every view)."""
    if cfg["obj_color_prob"] <= 0 and cfg["obj_pattern_prob"] <= 0:
        return None
    r = _rng(seed, variant, ep, 7777, fr, 4)
    col_hit, pat_hit = r.random() < cfg["obj_color_prob"], r.random() < cfg["obj_pattern_prob"]
    feather = cfg["obj_feather"] * s
    if pat_hit:
        def colour():
            rad, ang = r.uniform(0, 60), r.uniform(0, 2 * np.pi)
            return (r.uniform(30, 85), rad * np.cos(ang), rad * np.sin(ang))
        return {"kind": "pattern", "type": int(r.integers(0, 3)), "period": cfg["obj_pattern_scale"] * s * r.uniform(0.6, 1.6),
                "angle": r.uniform(0, np.pi), "c1": colour(), "c2": colour(), "feather": feather}
    if col_hit:
        tint_r, tint_a = r.uniform(0, cfg["obj_tint"]), r.uniform(0, 2 * np.pi)
        return {"kind": "color", "rot": np.radians(r.uniform(-cfg["obj_hue_deg"], cfg["obj_hue_deg"])),
                "chroma": r.uniform(1 - cfg["obj_chroma_range"], 1 + cfg["obj_chroma_range"]),
                "dl": 100.0 * r.uniform(-cfg["obj_light_range"], cfg["obj_light_range"]),
                "tint": (tint_r * np.cos(tint_a), tint_r * np.sin(tint_a)), "feather": feather}
    return None


# ----------------------------------------------------------------------------- object recolour (CIE LAB, D65)

_M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]],
              np.float32)
_MINV = np.linalg.inv(_M).astype(np.float32)
_WHITE = np.array([0.95047, 1.0, 1.08883], np.float32)
_D = 6.0 / 29.0


def _srgb_to_lab(rgb):
    c = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = (c @ _M.T) / _WHITE
    f = np.where(xyz > _D ** 3, np.cbrt(np.maximum(xyz, 0)), xyz / (3 * _D ** 2) + 4.0 / 29.0)
    return 116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])


def _lab_to_srgb(L, a, b):
    fy = (L + 16) / 116
    f = np.stack([fy + a / 500, fy, fy - b / 200], -1)
    xyz = np.where(f > _D, f ** 3, 3 * _D ** 2 * (f - 4.0 / 29.0)) * _WHITE
    c = np.clip(xyz @ _MINV.T, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055).astype(np.float32)


def _mask_box(mask, margin):
    rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    H, W = mask.shape
    return (max(0, rows[0] - margin), min(H, rows[-1] + 1 + margin), max(0, cols[0] - margin), min(W, cols[-1] + 1 + margin))


def pattern_field(kind, period, angle, ys, xs, cy, cx):
    """0/1 pattern (0 stripes, 1 checker, 2 dots) in image coordinates around the mask centroid, so it moves with
    the object (it cannot follow folds: there is no surface parameterisation in a video)."""
    u = (xs - cx) * np.cos(angle) + (ys - cy) * np.sin(angle)
    v = -(xs - cx) * np.sin(angle) + (ys - cy) * np.cos(angle)
    h = period / 2
    if kind == 0:
        return np.floor(u / h) % 2
    if kind == 1:
        return (np.floor(u / h) + np.floor(v / h)) % 2
    du, dv = u - period * np.round(u / period), v - period * np.round(v / period)
    return (du * du + dv * dv < (0.3 * period) ** 2).astype(np.float32)


def recolor_object(frame, mask, op):
    """New colour or pattern inside the mask; lightness detail (shading, folds) is kept. uint8 in, uint8 out."""
    if mask is None or op is None or not mask.any():
        return frame
    margin = int(np.ceil(3 * op["feather"])) + 1
    y0, y1, x0, x1 = _mask_box(mask, margin)
    sub = frame[y0:y1, x0:x1].astype(np.float32) * np.float32(1 / 255)
    m = mask[y0:y1, x0:x1].astype(np.float32)
    alpha = _gauss_blur(m[..., None], op["feather"])[..., 0] if op["feather"] > 0.05 else m
    L, a, b = _srgb_to_lab(sub)
    if op["kind"] == "color":
        c, sn = np.cos(op["rot"]), np.sin(op["rot"])
        a2 = op["chroma"] * (c * a - sn * b) + op["tint"][0]
        b2 = op["chroma"] * (sn * a + c * b) + op["tint"][1]
        L2 = L + op["dl"]
    else:
        ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        my, mx = np.nonzero(mask)
        w = pattern_field(op["type"], op["period"], op["angle"], ys, xs, float(my.mean()), float(mx.mean()))
        c1, c2 = op["c1"], op["c2"]
        meanL = float((L * m).sum() / max(m.sum(), 1))
        L2 = np.where(w > 0, c1[0], c2[0]) + (L - meanL)
        a2 = np.where(w > 0, c1[1], c2[1])
        b2 = np.where(w > 0, c1[2], c2[2])
    rgb = _lab_to_srgb(np.clip(L2, 0, 100).astype(np.float32), a2.astype(np.float32), b2.astype(np.float32))
    out = sub + (rgb - sub) * alpha[..., None]
    res = frame.copy()
    res[y0:y1, x0:x1] = (np.clip(out, 0, 1) * 255.0 + 0.5).astype(np.uint8)
    return res


# ----------------------------------------------------------------------------- image ops (float32 RGB in [0, 1])

def _geo_matrix(p, H, W):
    """Inverse maps (output -> input) for the crop/rotate stage and the zoom/translate stage."""
    cx, cy = (W - 1) / 2, (H - 1) / 2
    mats = []
    if p["zoom"] is not None:  # out = s*in + c(1-s) + t  ->  in = c + (out - c - t)/s
        s, tx, ty = p["zoom"]
        mats.append(np.array([[1 / s, 0, cx - (cx + tx) / s], [0, 1 / s, cy - (cy + ty) / s]]))
    if p["geo"] is not None:  # crop (scale k, centre shift) then resize back, then rotate about the centre
        k, dx, dy, th = p["geo"]
        c, sn = np.cos(th), np.sin(th)
        mats.append(np.array([[k * c, -k * sn, cx + dx - k * (c * cx - sn * cy)],
                              [k * sn, k * c, cy + dy - k * (sn * cx + c * cy)]]))
    return mats


_GRID = {}


def _grid(H, W):
    if (H, W) not in _GRID:
        _GRID.clear()
        ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
        _GRID[(H, W)] = (xs, ys)
    return _GRID[(H, W)]


def _warp(frame, mats):
    """Bilinear warp of a uint8 RGB frame through a chain of inverse maps; black outside the frame after any stage.
    Returns float32 in [0, 1]."""
    H, W = frame.shape[:2]
    xs, ys = _grid(H, W)
    valid = None
    for m in mats:
        xs, ys = (m[0, 0] * xs + m[0, 1] * ys + np.float32(m[0, 2]), m[1, 0] * xs + m[1, 1] * ys + np.float32(m[1, 2]))
        ok = (xs > -0.5) & (xs < W - 0.5) & (ys > -0.5) & (ys < H - 0.5)
        valid = ok if valid is None else valid & ok
    xs = np.clip(xs, 0, max(W - 1.001, 0))
    ys = np.clip(ys, 0, max(H - 1.001, 0))
    x0 = xs.astype(np.int32)
    y0 = ys.astype(np.int32)
    wx = (xs - x0).astype(np.float32)[..., None]
    wy = (ys - y0).astype(np.float32)[..., None]
    # pack RGB(+pad) into one uint32 per pixel so each gather moves 4 bytes
    rgba = np.zeros((H + 1, W + 1, 4), np.uint8)
    rgba[:H, :W, :3] = frame
    rgba[H, :W, :3] = frame[H - 1]
    rgba[:, W] = rgba[:, W - 1]
    packed = rgba.reshape(-1).view(np.uint32)
    i00 = y0 * (W + 1) + x0
    def g(idx):
        return packed.take(idx).view(np.uint8).reshape(H, W, 4)[..., :3].astype(np.float32)
    top = g(i00)
    top += (g(i00 + 1) - top) * wx
    bot = g(i00 + W + 1)
    bot += (g(i00 + W + 2) - bot) * wx
    top += (bot - top) * wy
    top *= np.float32(1.0 / 255.0)
    if valid is not None:
        top[~valid] = 0.0
    return top


def _brightness(v, a):
    return v * (1 + a) if a < 0 else v * (1 - a) + a


def _contrast(v, c):
    """augmax.functional.adjust_contrast (invertible S-curve)."""
    slant = np.tan((c + 1.0) * (np.pi / 4))
    if abs(slant - 1) < 1e-6:
        return v
    p1 = (slant - slant ** 2) / (2 * (1 - slant ** 2))
    p2 = 1 - p1
    out = slant * (v - 0.5) + 0.5
    out = np.where(v < p1, v / slant, out)
    out = np.where(v > p2, v / slant + 1 - 1 / slant, out)
    return out.astype(np.float32)


def _rgb_to_hsv(img):
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    maxc, minc = img.max(-1), img.min(-1)
    delta = maxc - minc
    s = np.where(maxc > 0, delta / np.maximum(maxc, 1e-12), 0)
    d = np.maximum(delta, 1e-12)
    rc, gc, bc = (maxc - r) / d, (maxc - g) / d, (maxc - b) / d
    h = np.where(maxc == r, bc - gc, np.where(maxc == g, 2 + rc - bc, 4 + gc - rc))
    h = np.where(delta > 0, (h / 6.0) % 1.0, 0)
    return h.astype(np.float32), s.astype(np.float32), maxc


def _hsv_to_rgb(h, s, v):
    i = np.floor(h * 6.0)
    f = h * 6.0 - i
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    i = i.astype(np.int32) % 6
    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    b = np.choose(i, [p, p, t, v, v, q])
    return np.stack([r, g, b], -1).astype(np.float32)


def _color(img, amounts):
    """augmax.ColorJitter: brightness and contrast on V, hue shift, saturation scaled like brightness.
    (augmax 0.x drops the saturation result because of a bug, so in the reference runs saturation had no effect;
    here it works as named. Set saturation to 0 to match those runs exactly.)"""
    if "hue" in amounts:  # full HSV round trip only when the hue moves
        h, s, v = _rgb_to_hsv(img)
        if "brightness" in amounts:
            v = _brightness(v, amounts["brightness"])
        if "contrast" in amounts:
            v = _contrast(v, amounts["contrast"])
        h = (h + amounts["hue"]) % 1.0
        if "saturation" in amounts:
            s = np.clip(_brightness(s, amounts["saturation"]), 0, 1)
        return _hsv_to_rgb(h, s, np.clip(v, 0, 1))
    # Same hue: every channel is c = v - s*v*k(hue), so c' = v' - (s'v'/(s v)) * (v - c). No HSV conversion needed.
    v = img.max(-1)
    nv = v
    if "brightness" in amounts:
        nv = _brightness(nv, amounts["brightness"])
    if "contrast" in amounts:
        nv = _contrast(nv, amounts["contrast"])
    nv = np.clip(nv, 0, 1).astype(np.float32)
    if "saturation" in amounts:
        delta = v - img.min(-1)
        s = delta / np.maximum(v, 1e-6)
        ns = np.clip(_brightness(s, amounts["saturation"]), 0, 1)
        k = np.where(delta > 1e-6, ns * nv / np.maximum(delta, 1e-6), 0).astype(np.float32)
    else:
        k = (nv / np.maximum(v, 1e-6)).astype(np.float32)
    out = (v[..., None] - img)
    out *= -k[..., None]
    out += nv[..., None]
    return out


def _band_matrix(n, k):
    """n x n matrix that convolves with kernel k along one axis, edge pixels repeated."""
    r = len(k) // 2
    m = np.zeros((n, n), np.float32)
    idx = np.arange(n)
    for i, w in enumerate(k):
        np.add.at(m, (idx, np.clip(idx + i - r, 0, n - 1)), w)
    return m


def _gauss_blur(img, sigma):
    r = max(1, int(np.ceil(3 * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    H, W, C = img.shape
    out = _band_matrix(H, k) @ img.reshape(H, W * C)
    out = out.reshape(H, W, C).transpose(0, 2, 1).reshape(H * C, W) @ _band_matrix(W, k).T
    return np.ascontiguousarray(out.reshape(H, C, W).transpose(0, 2, 1))


def _motion_blur(img, angle, length, K):
    """Line-segment kernel (reference _line_kernel), zero padding like conv 'SAME'."""
    c = (K - 1) / 2.0
    ys, xs = np.mgrid[0:K, 0:K].astype(np.float32)
    dx, dy = xs - c, ys - c
    ux, uy = np.cos(angle), np.sin(angle)
    mask = (np.abs(-uy * dx + ux * dy) < 0.5) & (np.abs(ux * dx + uy * dy) <= length / 2.0)
    kern = mask.astype(np.float32)
    kern /= kern.sum() + 1e-8
    H, W = img.shape[:2]
    r = K // 2
    padded = np.pad(img, ((r, K - 1 - r), (r, K - 1 - r), (0, 0)))
    out = np.zeros_like(img)
    for (i, j) in zip(*np.nonzero(kern)):
        out += kern[i, j] * padded[i:i + H, j:j + W]
    return out


def _resize_matrix(n_in, n_out):
    """Linear (triangle) resampling matrix, antialiased when shrinking (like jax.image.resize 'bilinear')."""
    scale = n_out / n_in
    support = max(1.0, 1.0 / scale)
    centers = (np.arange(n_out) + 0.5) / scale - 0.5
    x = np.arange(n_in)[None, :] - centers[:, None]
    w = np.maximum(0.0, 1.0 - np.abs(x) / support)
    w /= np.maximum(w.sum(1, keepdims=True), 1e-12)
    return w.astype(np.float32)


def _resize(img, h, w):
    H, W = img.shape[:2]
    a = _resize_matrix(H, h)
    b = _resize_matrix(W, w)
    out = np.tensordot(a, img, axes=(1, 0))            # h, W, C
    return np.tensordot(out, b, axes=(1, 1)).transpose(0, 2, 1)  # h, w, C


def apply(frame, plan, noise_rng=None, mask=None):
    """Augment one uint8 RGB frame (H, W, 3) with a plan from make_plan. Returns uint8 RGB.
    mask: (H, W) bool object mask for the object recolour (None = no object op)."""
    H, W = frame.shape[:2]
    if plan["drop"]:
        return np.full_like(frame, 128)
    if plan.get("obj") is not None and mask is not None:
        frame = recolor_object(frame, mask, plan["obj"])
    mats = _geo_matrix(plan, H, W)
    img = _warp(frame, mats) if mats else frame.astype(np.float32) * np.float32(1.0 / 255.0)
    if plan["color"]:
        img = _color(img, plan["color"])
    if plan["blur"]:
        img = _gauss_blur(img, plan["blur"])
    if plan["gamma"] is not None:
        img = np.power(np.clip(img, 0, 1), plan["gamma"], dtype=np.float32)
    if plan["gain"] is not None:
        img = img * plan["gain"]
    if plan["noise"]:
        rng = noise_rng if noise_rng is not None else np.random.default_rng()
        img = img + rng.standard_normal(img.shape, dtype=np.float32) * np.float32(plan["noise"])
    if plan["motion"]:
        img = _motion_blur(img, *plan["motion"])
    if plan["jpeg"]:
        img = _resize(_resize(img, max(1, int(H * plan["jpeg"])), max(1, int(W * plan["jpeg"]))), H, W)
    if plan["cutout"]:
        y0, y1, x0, x1 = plan["cutout"]
        img[max(0, int(np.ceil(y0))):max(0, int(np.ceil(y1))), max(0, int(np.ceil(x0))):max(0, int(np.ceil(x1)))] = 0.5
    return (np.clip(img, 0, 1) * 255.0 + 0.5).astype(np.uint8)


def augment_frame(frame, cfg, variant, ep, cam_idx, frame_idx, is_top, mask=None):
    """Deterministic augmentation of one frame: same inputs -> same output (preview == export)."""
    plan = make_plan(cfg, variant, ep, cam_idx, frame_idx, is_top, frame.shape)
    return apply(frame, plan, _rng(cfg["seed"], variant, ep, cam_idx, frame_idx, 3), mask)
