import numpy as np
import pywt


def soft(c, t):
    return np.sign(c) * np.maximum(np.abs(c) - t, 0)


def mad_sigma(y, wavelet="db1"):
    _, (_, _, hh) = pywt.dwt2(y, wavelet)
    return np.median(np.abs(hh)) / 0.6745


def bayes_threshold(band, sigma):
    sx2 = max(np.mean(band ** 2) - sigma ** 2, 0.0)
    if sx2 == 0:
        return np.max(np.abs(band))
    return sigma ** 2 / np.sqrt(sx2)


def wavelet_denoise(y, sigma, wavelet="sym8", levels=4, rule="bayes"):
    coeffs = pywt.wavedec2(y, wavelet, level=levels, mode="symmetric")
    out = [coeffs[0]]
    universal = sigma * np.sqrt(2 * np.log(y.size))
    for detail in coeffs[1:]:
        bands = []
        for b in detail:
            t = bayes_threshold(b, sigma) if rule == "bayes" else universal
            bands.append(soft(b, t))
        out.append(tuple(bands))
    rec = pywt.waverec2(out, wavelet, mode="symmetric")
    return rec[: y.shape[0], : y.shape[1]]
