import numpy as np
from scipy.ndimage import gaussian_filter


def _mirror(x):
    top = np.hstack([x, x[:, ::-1]])
    return np.vstack([top, top[::-1]])


def wiener(y, sigma, psd_smooth=3.0):
    h, w = y.shape
    m = y.mean()
    Y = np.fft.fft2(_mirror(y - m))
    n = Y.size
    P = gaussian_filter(np.abs(Y) ** 2 / n, psd_smooth, mode="wrap")
    H = np.clip(P - sigma ** 2, 0, None) / np.maximum(P, 1e-12)
    H[0, 0] = 1.0
    return np.real(np.fft.ifft2(H * Y))[:h, :w] + m


def wiener_oracle(y, x, sigma):
    h, w = y.shape
    m = y.mean()
    Y = np.fft.fft2(_mirror(y - m))
    X = np.fft.fft2(_mirror(x - x.mean()))
    S = np.abs(X) ** 2 / X.size
    H = S / (S + sigma ** 2)
    H[0, 0] = 1.0
    return np.real(np.fft.ifft2(H * Y))[:h, :w] + m
