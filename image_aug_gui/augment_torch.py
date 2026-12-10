"""GPU (PyTorch) version of augment.apply: the same operations, order and formulas, run on a CUDA device.

The random plan (make_plan) is shared with the CPU path, so a frame gets the same crop, rotation, colour shift, cutout
... on CPU and GPU. Only the sensor-noise pattern differs (torch's generator), plus float rounding (±1 grey level).
Preview and export always use the same device, so the preview still equals the saved video exactly.

torch is optional: without it (or without a GPU) everything runs on the numpy CPU path.
"""
import numpy as np

import augment as A

_AUGMENTERS = {}


def torch_available():
    try:
        import torch  # noqa: F401
        return True
    except Exception:  # ImportError or a broken CUDA install
        return False


def devices():
    """[(id, label)] the GUI can offer: CUDA devices first, CPU last."""
    out = []
    if torch_available():
        import torch
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                out.append((f"cuda:{i}", f"GPU {i}: {torch.cuda.get_device_name(i)}"))
    out.append(("cpu", "CPU (numpy)"))
    return out


def resolve(device):
    """'auto' -> first GPU if torch + CUDA work, else 'cpu'. Unknown GPU ids fall back to CPU with a reason."""
    ids = [d for d, _ in devices()]
    if device in (None, "", "auto"):
        return ids[0]
    if device in ids or device == "torch-cpu":
        return device
    if device == "cuda" and ids[0].startswith("cuda"):
        return ids[0]
    raise ValueError(f"사용할 수 없는 장치: {device} (가능: {', '.join(ids)})")


def get_augmenter(device):
    """Callable augment_frame(frame, cfg, variant, ep, cam_idx, frame_idx, is_top, mask=None) -> uint8 RGB for this device."""
    if device == "cpu":
        return A.augment_frame
    if device not in _AUGMENTERS:
        _AUGMENTERS[device] = TorchAugmenter("cpu" if device == "torch-cpu" else device)
    return _AUGMENTERS[device].augment_frame


class TorchAugmenter:
    def __init__(self, device):
        import torch
        self.torch = torch
        self.dev = torch.device(device)
        self.grids = {}
        self.mats = {}

    # ------------------------------------------------------------------ helpers
    def _grid(self, H, W):
        if (H, W) not in self.grids:
            self.grids.clear()
            t = self.torch
            ys, xs = t.meshgrid(t.arange(H, device=self.dev, dtype=t.float32),
                                t.arange(W, device=self.dev, dtype=t.float32), indexing="ij")
            self.grids[(H, W)] = (xs, ys)
        return self.grids[(H, W)]

    def _resize_mats(self, H, W, h, w):
        key = (H, W, h, w)
        if key not in self.mats:
            t = self.torch
            self.mats[key] = (t.from_numpy(A._resize_matrix(H, h)).to(self.dev), t.from_numpy(A._resize_matrix(W, w)).to(self.dev))
        return self.mats[key]

    # ------------------------------------------------------------------ ops (mirror augment.py)
    def _warp(self, frame, mats):
        t = self.torch
        H, W = frame.shape[:2]
        xs, ys = self._grid(H, W)
        valid = None
        for m in mats:
            xs, ys = (float(m[0, 0]) * xs + float(m[0, 1]) * ys + float(m[0, 2]),
                      float(m[1, 0]) * xs + float(m[1, 1]) * ys + float(m[1, 2]))
            ok = (xs > -0.5) & (xs < W - 0.5) & (ys > -0.5) & (ys < H - 0.5)
            valid = ok if valid is None else valid & ok
        xs = xs.clamp(0, max(W - 1.001, 0))
        ys = ys.clamp(0, max(H - 1.001, 0))
        x0 = xs.to(t.int64)
        y0 = ys.to(t.int64)
        wx = (xs - x0)[..., None]
        wy = (ys - y0)[..., None]
        pad = t.zeros((H + 1, W + 1, 3), dtype=t.float32, device=self.dev)
        pad[:H, :W] = frame
        pad[H, :W] = frame[H - 1]
        pad[:, W] = pad[:, W - 1]
        flat = pad.reshape(-1, 3)
        i00 = y0 * (W + 1) + x0
        top = flat[i00]
        top = top + (flat[i00 + 1] - top) * wx
        bot = flat[i00 + W + 1]
        bot = bot + (flat[i00 + W + 2] - bot) * wx
        out = (top + (bot - top) * wy) * (1.0 / 255.0)
        if valid is not None:
            out[~valid] = 0.0
        return out

    @staticmethod
    def _brightness(v, a):
        return v * (1 + a) if a < 0 else v * (1 - a) + a

    def _contrast(self, v, c):
        t = self.torch
        slant = float(np.tan((c + 1.0) * (np.pi / 4)))
        if abs(slant - 1) < 1e-6:
            return v
        p1 = (slant - slant ** 2) / (2 * (1 - slant ** 2))
        p2 = 1 - p1
        out = slant * (v - 0.5) + 0.5
        out = t.where(v < p1, v / slant, out)
        return t.where(v > p2, v / slant + 1 - 1 / slant, out)

    def _rgb_to_hsv(self, img):
        t = self.torch
        r, g, b = img[..., 0], img[..., 1], img[..., 2]
        maxc, minc = img.amax(-1), img.amin(-1)
        delta = maxc - minc
        s = t.where(maxc > 0, delta / maxc.clamp_min(1e-12), t.zeros_like(maxc))
        d = delta.clamp_min(1e-12)
        rc, gc, bc = (maxc - r) / d, (maxc - g) / d, (maxc - b) / d
        h = t.where(maxc == r, bc - gc, t.where(maxc == g, 2 + rc - bc, 4 + gc - rc))
        h = t.where(delta > 0, t.remainder(h / 6.0, 1.0), t.zeros_like(h))
        return h, s, maxc

    def _hsv_to_rgb(self, h, s, v):
        t = self.torch
        i = t.floor(h * 6.0)
        f = h * 6.0 - i
        p, q, u = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
        i = i.to(t.int64) % 6
        choices = t.stack([v, q, p, p, u, v, u, v, v, q, p, p, p, p, u, v, v, q], 0).reshape(3, 6, *v.shape)
        idx = i[None, None].expand(3, 1, *v.shape)
        return t.gather(choices, 1, idx)[:, 0].permute(1, 2, 0)

    def _color(self, img, amounts):
        t = self.torch
        if "hue" in amounts:
            h, s, v = self._rgb_to_hsv(img)
            if "brightness" in amounts:
                v = self._brightness(v, amounts["brightness"])
            if "contrast" in amounts:
                v = self._contrast(v, amounts["contrast"])
            h = t.remainder(h + amounts["hue"], 1.0)
            if "saturation" in amounts:
                s = self._brightness(s, amounts["saturation"]).clamp(0, 1)
            return self._hsv_to_rgb(h, s, v.clamp(0, 1))
        v = img.amax(-1)
        nv = v
        if "brightness" in amounts:
            nv = self._brightness(nv, amounts["brightness"])
        if "contrast" in amounts:
            nv = self._contrast(nv, amounts["contrast"])
        nv = nv.clamp(0, 1)
        if "saturation" in amounts:
            delta = v - img.amin(-1)
            s = delta / v.clamp_min(1e-6)
            ns = self._brightness(s, amounts["saturation"]).clamp(0, 1)
            k = t.where(delta > 1e-6, ns * nv / delta.clamp_min(1e-6), t.zeros_like(v))
        else:
            k = nv / v.clamp_min(1e-6)
        return nv[..., None] - (v[..., None] - img) * k[..., None]

    def _gauss_blur(self, img, sigma):
        t, F = self.torch, self.torch.nn.functional
        r = max(1, int(np.ceil(3 * sigma)))
        x = np.arange(-r, r + 1, dtype=np.float32)
        k = np.exp(-0.5 * (x / sigma) ** 2)
        k = t.from_numpy((k / k.sum()).astype(np.float32)).to(self.dev)
        c = img.permute(2, 0, 1)[:, None]                          # (3, 1, H, W)
        c = F.conv2d(F.pad(c, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))
        c = F.conv2d(F.pad(c, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
        return c[:, 0].permute(1, 2, 0)

    def _motion_blur(self, img, angle, length, K):
        t, F = self.torch, self.torch.nn.functional
        c = (K - 1) / 2.0
        ys, xs = np.mgrid[0:K, 0:K].astype(np.float32)
        dx, dy = xs - c, ys - c
        ux, uy = np.cos(angle), np.sin(angle)
        mask = (np.abs(-uy * dx + ux * dy) < 0.5) & (np.abs(ux * dx + uy * dy) <= length / 2.0)
        kern = mask.astype(np.float32)
        kern /= kern.sum() + 1e-8
        r = K // 2
        x = F.pad(img.permute(2, 0, 1)[:, None], (r, K - 1 - r, r, K - 1 - r))
        out = F.conv2d(x, t.from_numpy(kern).to(self.dev).view(1, 1, K, K))
        return out[:, 0].permute(1, 2, 0)

    def _resize(self, img, h, w):
        H, W = img.shape[:2]
        a, b = self._resize_mats(H, W, h, w)
        return self.torch.einsum("hH,HWc,wW->hwc", a, img, b)

    # ------------------------------------------------------------------ entry points
    def apply(self, frame, plan, noise_seed, mask=None):
        t = self.torch
        H, W = frame.shape[:2]
        if plan["drop"]:
            return np.full_like(frame, 128)
        if plan.get("obj") is not None and mask is not None:
            # Object recolour works on the object's bounding box only; the shared numpy code keeps CPU == GPU exactly.
            frame = A.recolor_object(frame, mask, plan["obj"])
        with t.inference_mode():
            f = t.from_numpy(np.ascontiguousarray(frame)).to(self.dev, non_blocking=True).to(t.float32)
            mats = A._geo_matrix(plan, H, W)
            img = self._warp(f, mats) if mats else f * (1.0 / 255.0)
            if plan["color"]:
                img = self._color(img, plan["color"])
            if plan["blur"]:
                img = self._gauss_blur(img, plan["blur"])
            if plan["gamma"] is not None:
                img = img.clamp(0, 1).pow(float(plan["gamma"]))
            if plan["gain"] is not None:
                img = img * t.as_tensor(plan["gain"], device=self.dev)
            if plan["noise"]:
                g = t.Generator(device=self.dev)
                g.manual_seed(int(noise_seed))
                img = img + t.randn(img.shape, generator=g, device=self.dev) * float(plan["noise"])
            if plan["motion"]:
                img = self._motion_blur(img, *plan["motion"])
            if plan["jpeg"]:
                img = self._resize(self._resize(img, max(1, int(H * plan["jpeg"])), max(1, int(W * plan["jpeg"]))), H, W)
            if plan["cutout"]:
                y0, y1, x0, x1 = plan["cutout"]
                img = img.clone()
                img[max(0, int(np.ceil(y0))):max(0, int(np.ceil(y1))), max(0, int(np.ceil(x0))):max(0, int(np.ceil(x1)))] = 0.5
            out = (img.clamp(0, 1) * 255.0 + 0.5).to(t.uint8)
            return out.cpu().numpy()

    def augment_frame(self, frame, cfg, variant, ep, cam_idx, frame_idx, is_top, mask=None):
        plan = A.make_plan(cfg, variant, ep, cam_idx, frame_idx, is_top, frame.shape)
        seed = A._rng(cfg["seed"], variant, ep, cam_idx, frame_idx, 3).integers(0, 2**62)
        return self.apply(frame, plan, seed, mask)
