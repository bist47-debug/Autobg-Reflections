"""GPU drop-in for cv2.GaussianBlur (11-30). The finishing / layer steps spend most of their time in large
Gaussian blurs on full-resolution images; this runs the same blur (same kernel size rule, same borders) on the
GPU with torch and hands back a numpy array, so the rest of the code is unchanged.
install() swaps cv2.GaussianBlur for big images only; small ones stay on the CPU (transfer would cost more)."""
import numpy as np, cv2, torch
import torch.nn.functional as F

_cpu_blur = cv2.GaussianBlur
_DEV = None
_MIN_PIX = 300_000
_kcache = {}


def _kernel(k, sigma, dev):
    key = (k, round(float(sigma), 6), str(dev))
    if key not in _kcache:
        g = cv2.getGaussianKernel(k, sigma, cv2.CV_64F).astype(np.float32).ravel()
        _kcache[key] = torch.from_numpy(g).to(dev)
    return _kcache[key]


def _ksize(sigma, depth_float):
    # OpenCV: ksize = round(sigma * (depth == CV_8U ? 3 : 4) * 2 + 1) | 1
    return max(1, int(round(sigma * (4 if depth_float else 3) * 2 + 1)) | 1)


def gaussian_blur(src, ksize, sigmaX, dst=None, sigmaY=0, borderType=cv2.BORDER_DEFAULT, **kw):
    a = np.asarray(src)
    if _DEV is None or a.ndim < 2 or a.shape[0] * a.shape[1] < _MIN_PIX or a.dtype not in (np.float32, np.float64, np.uint8) \
            or borderType not in (cv2.BORDER_DEFAULT, cv2.BORDER_REFLECT_101, cv2.BORDER_CONSTANT) or dst is not None or kw:
        return _cpu_blur(src, ksize, sigmaX, dst=dst, sigmaY=sigmaY, borderType=borderType, **kw)
    sx = float(sigmaX); sy = float(sigmaY) if sigmaY else sx
    isf = a.dtype != np.uint8
    kw_, kh_ = (ksize if ksize else (0, 0))
    kx = kw_ if kw_ and kw_ > 0 else _ksize(sx, isf)
    ky = kh_ if kh_ and kh_ > 0 else _ksize(sy, isf)
    if (kx > 1 and (kx > 2 * a.shape[1])) or (ky > 1 and ky > 2 * a.shape[0]):
        return _cpu_blur(src, ksize, sigmaX, sigmaY=sigmaY, borderType=borderType)
    t = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(_DEV, non_blocking=True)
    chan = t.ndim == 3
    t = t.permute(2, 0, 1)[None] if chan else t[None, None]                  # 1 x C x H x W
    C = t.shape[1]
    mode = "constant" if borderType == cv2.BORDER_CONSTANT else "reflect"     # torch 'reflect' = OpenCV REFLECT_101
    if kx > 1:
        gx = _kernel(kx, sx, _DEV).view(1, 1, 1, kx).repeat(C, 1, 1, 1)
        t = F.conv2d(F.pad(t, (kx // 2, kx // 2, 0, 0), mode=mode), gx, groups=C)
    if ky > 1:
        gy = _kernel(ky, sy, _DEV).view(1, 1, ky, 1).repeat(C, 1, 1, 1)
        t = F.conv2d(F.pad(t, (0, 0, ky // 2, ky // 2), mode=mode), gy, groups=C)
    t = t[0].permute(1, 2, 0) if chan else t[0, 0]
    out = t.cpu().numpy()
    if a.dtype == np.uint8:
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)
    return out.astype(a.dtype, copy=False)


def install(device="cuda", min_pixels=300_000):
    """route big cv2.GaussianBlur calls to the GPU (all modules use cv2.GaussianBlur through the cv2 module)"""
    global _DEV, _MIN_PIX
    if device == "cuda" and not torch.cuda.is_available():
        return False
    _DEV, _MIN_PIX = torch.device(device), int(min_pixels)
    cv2.GaussianBlur = gaussian_blur
    return True
