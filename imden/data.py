import numpy as np
from skimage import data
from skimage.color import rgb2gray
from skimage.util import img_as_float

TEST = ["camera", "astronaut", "coins", "chelsea", "brick", "grass"]
CALIB = ["moon", "gravel", "coffee"]


def load(name):
    im = getattr(data, name)()
    if im.ndim == 3:
        im = rgb2gray(im[..., :3])
    return img_as_float(im).astype(np.float64)


def add_gaussian_noise(x, sigma255, seed=0):
    rng = np.random.default_rng(seed)
    return x + (sigma255 / 255.0) * rng.standard_normal(x.shape)


def bump_and_square(n=256):
    r, c = np.mgrid[:n, :n].astype(float)
    im = 0.2 + 0.55 * np.exp(-((r - n / 2) ** 2 + (c - 0.35 * n) ** 2) / (2 * (0.16 * n) ** 2))
    im[int(0.39 * n):int(0.61 * n), int(0.66 * n):int(0.88 * n)] = 0.85
    return im
