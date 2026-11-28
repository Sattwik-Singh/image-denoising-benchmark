"""
Classical image denoising benchmark: local Wiener, Haar wavelet soft-threshold,
and Total Variation (Chambolle's dual projection algorithm), all written from scratch.

Only NumPy and Pillow are used (no scipy, no scikit-image in this environment).
Images: matplotlib's bundled sample images (offline), converted to grayscale and
cropped to 256 x 256. Pixel range 0-255. Noise: additive white Gaussian,
sigma = 10, 25, 50, clipped to [0, 255]. Fixed seeds. Run: python3 image_denoising.py

Each method has ONE free parameter, chosen from a small grid by the best mean PSNR
over the same images. That makes the numbers optimistic (an oracle choice per
method), but it is the same rule for all three methods.

Quality: PSNR, and SSIM with the Gaussian 11x11 window (sigma 1.5) of Wang et al. 2004,
computed by hand here. This is NOT the default SSIM of scikit-image (which uses a
7x7 uniform window), so SSIM values are not comparable with skimage's default.
"""
import os
import numpy as np
import matplotlib
from matplotlib import cbook
from PIL import Image

SEED = 7
SIGMAS = [10, 25, 50]
WIENER_WINDOWS = [3, 5, 7, 9]
HAAR_C = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]     # threshold = c * sigma
TV_LAMBDAS = [5, 10, 20, 40, 80, 160]
TV_ITERS = 60
CROP = 256


def load_images():
    """Return dict name -> float array in [0, 255]. Photo and MRI are CROP x CROP; terrain is 88 x 120."""
    out = {}
    base = os.path.join(matplotlib.get_data_path(), "sample_data")
    # 1. Photograph (grayscale)
    im = np.asarray(Image.open(os.path.join(base, "grace_hopper.jpg")).convert("L"), dtype=float)
    out["grace_hopper"] = im[128:128 + CROP, 150:150 + CROP]
    # 2. MRI slice (256 x 256, uint16)
    with cbook.get_sample_data("s1045.ima.gz") as f:
        raw = f.read()
    mri = np.frombuffer(raw[-256 * 256 * 2:], dtype=np.uint16).reshape(256, 256).astype(float)
    out["mri_slice"] = 255 * (mri - mri.min()) / (mri.max() - mri.min())
    # 3. Terrain height map (bundled DEM), rescaled to 0-255
    dem = np.load(os.path.join(base, "topobathy.npz"))
    topo = dem["topo"] if "topo" in dem.files else dem[dem.files[0]]
    topo = topo[:88, :120].astype(float)       # native 91 x 120, cropped to multiples of 8
    out["terrain"] = 255 * (topo - topo.min()) / (topo.max() - topo.min())
    return out


# ----------------------------------------------------------------------------
# Quality metrics
# ----------------------------------------------------------------------------
def psnr(ref, img):
    mse = np.mean((ref - img) ** 2)
    return 10 * np.log10(255.0 ** 2 / mse)


def _gauss_kernel(size=11, sigma=1.5):
    r = np.arange(size) - size // 2
    g = np.exp(-(r ** 2) / (2 * sigma ** 2))
    return g / g.sum()


def _valid_gauss(a, w):
    """Separable 'valid' Gaussian filtering (no padding)."""
    k = len(w)
    t = sum(w[i] * a[i:a.shape[0] - k + 1 + i, :] for i in range(k))
    return sum(w[j] * t[:, j:t.shape[1] - k + 1 + j] for j in range(k))


def ssim(ref, img, L=255.0, K1=0.01, K2=0.03):
    w = _gauss_kernel()
    C1, C2 = (K1 * L) ** 2, (K2 * L) ** 2
    mu_x, mu_y = _valid_gauss(ref, w), _valid_gauss(img, w)
    sxx = _valid_gauss(ref * ref, w) - mu_x ** 2
    syy = _valid_gauss(img * img, w) - mu_y ** 2
    sxy = _valid_gauss(ref * img, w) - mu_x * mu_y
    m = ((2 * mu_x * mu_y + C1) * (2 * sxy + C2)) / ((mu_x ** 2 + mu_y ** 2 + C1) * (sxx + syy + C2))
    return float(m.mean())


# ----------------------------------------------------------------------------
# 1. Local Wiener filter (same rule as scipy.signal.wiener, noise variance known)
# ----------------------------------------------------------------------------
def box_mean(a, k):
    """Mean over a k x k window with reflected borders (k odd)."""
    p = k // 2
    ap = np.pad(a, p, mode="reflect")
    c = np.zeros((ap.shape[0] + 1, ap.shape[1] + 1))
    c[1:, 1:] = np.cumsum(np.cumsum(ap, axis=0), axis=1)
    s = c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]
    return s / (k * k)


def wiener(y, sigma, k):
    mu = box_mean(y, k)
    var = box_mean(y * y, k) - mu ** 2
    gain = np.maximum(var - sigma ** 2, 0) / np.maximum(var, 1e-12)
    return mu + gain * (y - mu)


# ----------------------------------------------------------------------------
# 2. Orthonormal 2D Haar wavelet, soft thresholding of detail coefficients
# ----------------------------------------------------------------------------
def haar_fwd(a):
    a00, a01 = a[0::2, 0::2], a[0::2, 1::2]
    a10, a11 = a[1::2, 0::2], a[1::2, 1::2]
    LL = (a00 + a01 + a10 + a11) / 2
    LH = (a00 + a01 - a10 - a11) / 2
    HL = (a00 - a01 + a10 - a11) / 2
    HH = (a00 - a01 - a10 + a11) / 2
    return LL, (LH, HL, HH)


def haar_inv(LL, details):
    LH, HL, HH = details
    out = np.empty((2 * LL.shape[0], 2 * LL.shape[1]))
    out[0::2, 0::2] = (LL + LH + HL + HH) / 2
    out[0::2, 1::2] = (LL + LH - HL - HH) / 2
    out[1::2, 0::2] = (LL - LH + HL - HH) / 2
    out[1::2, 1::2] = (LL - LH - HL + HH) / 2
    return out


def soft(x, t):
    return np.sign(x) * np.maximum(np.abs(x) - t, 0.0)


def haar_denoise(y, sigma, c, levels=3):
    a, stack = y, []
    for _ in range(levels):
        a, det = haar_fwd(a)
        stack.append(det)
    t = c * sigma
    for det in reversed(stack):
        a = haar_inv(a, tuple(soft(d, t) for d in det))
    return a


def haar_cycle_spin(y, sigma, c):
    """Average the Haar denoiser over 4 circular shifts (removes block artifacts)."""
    acc = np.zeros_like(y)
    for dx in (0, 1):
        for dy in (0, 1):
            shifted = np.roll(y, (dx, dy), axis=(0, 1))
            rec = haar_denoise(shifted, sigma, c)
            acc += np.roll(rec, (-dx, -dy), axis=(0, 1))
    return acc / 4


# ----------------------------------------------------------------------------
# 3. Total variation denoising (ROF model), Chambolle 2004 dual projection
#    min_u 0.5 ||u - f||^2 + lam * TV(u)
# ----------------------------------------------------------------------------
def grad(u):
    gx = np.zeros_like(u)
    gy = np.zeros_like(u)
    gx[:, :-1] = u[:, 1:] - u[:, :-1]
    gy[:-1, :] = u[1:, :] - u[:-1, :]
    return gx, gy


def div(px, py):
    """Negative adjoint of grad (backward differences, Neumann boundary)."""
    dx = np.zeros_like(px)
    dy = np.zeros_like(py)
    dx[:, 0] = px[:, 0]
    dx[:, 1:-1] = px[:, 1:-1] - px[:, :-2]
    dx[:, -1] = -px[:, -2]
    dy[0, :] = py[0, :]
    dy[1:-1, :] = py[1:-1, :] - py[:-2, :]
    dy[-1, :] = -py[-2, :]
    return dx + dy


def tv_denoise(f, lam, iters=TV_ITERS, tau=0.125):
    px = np.zeros_like(f)
    py = np.zeros_like(f)
    for _ in range(iters):
        w = div(px, py) - f / lam
        gx, gy = grad(w)
        norm = np.sqrt(gx ** 2 + gy ** 2)
        px = (px + tau * gx) / (1 + tau * norm)
        py = (py + tau * gy) / (1 + tau * norm)
    return f - lam * div(px, py)


# ----------------------------------------------------------------------------
def run():
    rng = np.random.default_rng(SEED)
    images = load_images()
    results = {}                      # (sigma, method, param) -> list of (psnr, ssim)
    noisy_scores = {}
    for sigma in SIGMAS:
        for name, clean in images.items():
            noisy = np.clip(clean + sigma * rng.standard_normal(clean.shape), 0, 255)
            noisy_scores.setdefault(sigma, []).append((psnr(clean, noisy), ssim(clean, noisy)))
            cands = {}
            for k in WIENER_WINDOWS:
                cands[("wiener", k)] = wiener(noisy, sigma, k)
            for c in HAAR_C:
                cands[("haar_cycle_spin", c)] = haar_cycle_spin(noisy, sigma, c)
            for lam in TV_LAMBDAS:
                cands[("tv", lam)] = tv_denoise(noisy, lam)
            for key, rec in cands.items():
                rec = np.clip(rec, 0, 255)
                results.setdefault((sigma,) + key, []).append((psnr(clean, rec), ssim(clean, rec)))

    print(f"seed={SEED}, images={list(images)}, crop={CROP}x{CROP}, TV iterations={TV_ITERS}")
    for sigma in SIGMAS:
        ns = np.array(noisy_scores[sigma])
        print(f"\nsigma={sigma}: noisy input  PSNR={ns[:, 0].mean():.2f} dB  SSIM={ns[:, 1].mean():.3f}")
        for method, grid in (("wiener", WIENER_WINDOWS), ("haar_cycle_spin", HAAR_C), ("tv", TV_LAMBDAS)):
            best = None
            for p in grid:
                arr = np.array(results[(sigma, method, p)])
                if best is None or arr[:, 0].mean() > best[1][:, 0].mean():
                    best = (p, arr)
            p, arr = best
            print(f"  {method:16s} best param={p}: PSNR={arr[:, 0].mean():.2f} dB  SSIM={arr[:, 1].mean():.3f}"
                  f"  (per image PSNR: {', '.join(f'{v:.2f}' for v in arr[:, 0])})")


if __name__ == "__main__":
    run()
