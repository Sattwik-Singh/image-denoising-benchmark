import numpy as np
from skimage.metrics import structural_similarity


def psnr(x_hat, x, data_range=1.0):
    mse = np.mean((x_hat - x) ** 2)
    return float(10 * np.log10(data_range ** 2 / mse))


def ssim(x_hat, x, data_range=1.0):
    return float(structural_similarity(x, x_hat, data_range=data_range, gaussian_weights=True,
                                       sigma=1.5, use_sample_covariance=False))
