import numpy as np
from skimage.restoration import denoise_tv_chambolle

import imden
from imden.tv import grad, div


def noisy_camera(s=25, n=128):
    x = imden.load("camera")[:n, :n]
    return x, imden.add_gaussian_noise(x, s, 0)


def test_div_is_negative_adjoint_of_grad():
    rng = np.random.default_rng(0)
    u = rng.standard_normal((30, 40))
    px, py = rng.standard_normal((2, 30, 40))
    gx, gy = grad(u)
    assert abs(np.sum(gx * px + gy * py) + np.sum(u * div(px, py))) < 1e-9


def test_tv_matches_skimage_objective():
    x, y = noisy_camera()
    lam = 0.08
    mine = imden.tv_denoise(y, lam, n_iter=500)
    ref = denoise_tv_chambolle(y, weight=lam, max_num_iter=500, eps=1e-7)
    assert imden.rof_energy(mine, y, lam) <= imden.rof_energy(ref, y, lam) * 1.001


def test_tv_preserves_constant_image():
    f = np.full((32, 32), 0.4)
    assert np.allclose(imden.tv_denoise(f, 0.1), f)


def test_wavelet_perfect_reconstruction_without_noise_threshold():
    x, _ = noisy_camera()
    assert np.allclose(imden.wavelet_denoise(x, 0.0), x, atol=1e-10)


def test_soft_threshold():
    c = np.array([-3.0, -0.5, 0.0, 0.5, 3.0])
    assert np.allclose(imden.soft(c, 1.0), [-2, 0, 0, 0, 2])


def test_mad_sigma_estimate():
    x, y = noisy_camera(25, 256)
    assert abs(imden.mad_sigma(y) * 255 - 25) < 3


def test_all_methods_improve_psnr():
    x, y = noisy_camera()
    s = 25 / 255
    base = imden.psnr(y, x)
    for out in [imden.wiener(y, s, 8.0), imden.wavelet_denoise(y, s), imden.tv_denoise(y, s)]:
        assert out.shape == x.shape
        assert imden.psnr(out, x) > base + 3


def test_wiener_oracle_beats_practical():
    x, y = noisy_camera()
    s = 25 / 255
    assert imden.psnr(imden.wiener_oracle(y, x, s), x) >= imden.psnr(imden.wiener(y, s, 8.0), x)


def test_psnr_known_value():
    x = np.zeros((10, 10))
    assert np.isclose(imden.psnr(x + 0.1, x), 20.0)
