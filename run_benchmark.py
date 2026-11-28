import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import imden

SIGMAS = [10, 25, 50]
SEEDS = [0, 1, 2]
TV_GRID = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
PSD_GRID = [1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 16.0, 24.0]
METHODS = ["wiener", "wavelet", "tv"]
LABELS = {"noisy": "Noisy", "wiener": "Wiener", "wavelet": "Wavelet (BayesShrink)", "tv": "Total Variation",
          "wiener_oracle": "Wiener (oracle PSD)"}


def center_crop(x, n=256):
    h, w = x.shape
    i, j = (h - n) // 2, (w - n) // 2
    return x[i:i + n, j:j + n]


def calibrate(out):
    imgs = {n: center_crop(imden.load(n)) for n in imden.CALIB}
    rows = []
    for s in SIGMAS:
        sig = s / 255
        for name, x in imgs.items():
            y = imden.add_gaussian_noise(x, s, 999)
            for c in TV_GRID:
                rows.append(dict(method="tv", param=c, sigma=s, image=name,
                                 psnr=imden.psnr(imden.tv_denoise(y, c * sig), x)))
            for p in PSD_GRID:
                rows.append(dict(method="wiener", param=p, sigma=s, image=name,
                                 psnr=imden.psnr(imden.wiener(y, sig, p), x)))
    df = pd.DataFrame(rows)
    df.to_csv(out / "calibration.csv", index=False)
    mean = df.groupby(["method", "param"]).psnr.mean()
    best = {m: float(mean[m].idxmax()) for m in ["tv", "wiener"]}
    return best, mean


def run_methods(y, sig, params, x=None):
    r = {
        "wiener": imden.wiener(y, sig, params["wiener"]),
        "wavelet": imden.wavelet_denoise(y, sig),
        "tv": imden.tv_denoise(y, params["tv"] * sig),
    }
    if x is not None:
        r["wiener_oracle"] = imden.wiener_oracle(y, x, sig)
    return r


def benchmark(out, params):
    rows = []
    for name in imden.TEST:
        x = imden.load(name)
        for s in SIGMAS:
            for seed in SEEDS:
                y = imden.add_gaussian_noise(x, s, 100 * s + seed)
                res = {"noisy": y, **run_methods(y, s / 255, params, x)}
                for m, xh in res.items():
                    rows.append(dict(image=name, sigma=s, seed=seed, method=m,
                                     psnr=imden.psnr(xh, x), ssim=imden.ssim(xh, x)))
        print(f"  {name} done")
    df = pd.DataFrame(rows)
    df.to_csv(out / "benchmark_raw.csv", index=False)
    agg = df.groupby(["image", "sigma", "method"])[["psnr", "ssim"]].mean().reset_index()
    agg.to_csv(out / "benchmark_per_image.csv", index=False)
    return df, agg


def summary_tables(agg):
    order = ["noisy", "wiener", "wavelet", "tv", "wiener_oracle"]
    tabs = {}
    for metric in ["psnr", "ssim"]:
        t = agg.pivot_table(index=["sigma", "image"], columns="method", values=metric)[order]
        t.columns = [LABELS[c] for c in order]
        tabs[metric] = t
    mean = agg.groupby(["sigma", "method"])[["psnr", "ssim"]].mean().unstack("method")
    return tabs, mean


def plot_summary(out, agg):
    mean = agg.groupby(["sigma", "method"])[["psnr", "ssim"]].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    width = 0.2
    for ax, metric in zip(axes, ["psnr", "ssim"]):
        for i, m in enumerate(["noisy"] + METHODS):
            v = mean[mean.method == m].set_index("sigma")[metric].reindex(SIGMAS)
            ax.bar(np.arange(len(SIGMAS)) + (i - 1.5) * width, v, width, label=LABELS[m])
        ax.set_xticks(range(len(SIGMAS)))
        ax.set_xticklabels([f"σ = {s}" for s in SIGMAS])
        ax.set_ylabel(metric.upper() + (" (dB)" if metric == "psnr" else ""))
        ax.set_title(f"Mean {metric.upper()} over {len(imden.TEST)} images")
        ax.grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "summary.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(SIGMAS), figsize=(14, 4), sharey=True)
    for ax, s in zip(axes, SIGMAS):
        d = agg[agg.sigma == s]
        base = d[d.method == "wavelet"].set_index("image").psnr
        for m, mk in zip(["wiener", "tv"], ["o", "s"]):
            v = d[d.method == m].set_index("image").psnr.reindex(base.index) - base
            ax.plot(range(len(base)), v, mk + "-", label=f"{LABELS[m]} − Wavelet")
        ax.axhline(0, c="k", lw=0.8)
        ax.set_xticks(range(len(base)))
        ax.set_xticklabels(base.index, rotation=30)
        ax.set_title(f"σ = {s}")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("PSNR difference vs wavelet (dB)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "per_image_vs_wavelet.png", dpi=130)
    plt.close(fig)


def show(ax, im, title):
    ax.imshow(np.clip(im, 0, 1), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def plot_examples(out, params):
    for name, s in [("camera", 25), ("astronaut", 25), ("grass", 25), ("camera", 50)]:
        x = imden.load(name)
        y = imden.add_gaussian_noise(x, s, 100 * s)
        res = run_methods(y, s / 255, params)
        fig, axes = plt.subplots(2, 5, figsize=(17, 7.6))
        show(axes[0, 0], x, "clean")
        show(axes[0, 1], y, f"noisy σ={s}\n{imden.psnr(y, x):.2f} dB / SSIM {imden.ssim(y, x):.3f}")
        for k, m in enumerate(METHODS):
            show(axes[0, k + 2], res[m], f"{LABELS[m]}\n{imden.psnr(res[m], x):.2f} dB / SSIM {imden.ssim(res[m], x):.3f}")
        axes[1, 0].axis("off")
        axes[1, 0].text(0.02, 0.5, "bottom row:\nmethod noise\n(noisy − denoised)\n\nstructure visible here\n= detail the method\nremoved from the image",
                        fontsize=10, va="center")
        show(axes[1, 1], 0.5 + (y - x) * 2, "true noise (×2)")
        for k, m in enumerate(METHODS):
            show(axes[1, k + 2], 0.5 + (y - res[m]) * 2, f"{LABELS[m]}: removed (×2)")
        fig.tight_layout()
        fig.savefig(out / f"example_{name}_s{s}.png", dpi=110)
        plt.close(fig)


def plot_zooms(out, params):
    s = 25
    cases = [("astronaut", (slice(40, 140), slice(380, 480)), "smooth shading"),
             ("camera", (slice(330, 430), slice(330, 430)), "grass texture"),
             ("chelsea", (slice(90, 190), slice(120, 220)), "fur and edges")]
    fig, axes = plt.subplots(len(cases), 5, figsize=(15, 3.2 * len(cases)))
    for row, (name, sl, note) in enumerate(cases):
        x = imden.load(name)
        y = imden.add_gaussian_noise(x, s, 100 * s)
        res = run_methods(y, s / 255, params)
        show(axes[row, 0], x[sl], f"{name}: {note}")
        show(axes[row, 1], y[sl], "noisy σ=25")
        for k, m in enumerate(METHODS):
            show(axes[row, k + 2], res[m][sl], LABELS[m])
    fig.tight_layout()
    fig.savefig(out / "zoom_crops.png", dpi=120)
    plt.close(fig)


def plot_staircase(out, params):
    s = 25
    x = imden.bump_and_square(256)
    y = imden.add_gaussian_noise(x, s, 5)
    res = run_methods(y, s / 255, params)
    strong = imden.tv_denoise(y, 3 * params["tv"] * s / 255)
    fig = plt.figure(figsize=(15, 7))
    gs = fig.add_gridspec(2, 5, height_ratios=[1, 1.1])
    for k, (im, t) in enumerate([(x, "clean: smooth bump + sharp square"), (y, "noisy σ=25"), (res["wiener"], "Wiener"),
                                 (res["wavelet"], "Wavelet"), (res["tv"], "Total Variation")]):
        show(fig.add_subplot(gs[0, k]), im, t)
    ax = fig.add_subplot(gs[1, :])
    r = 128
    cols = np.arange(256)
    ax.plot(cols, y[r], c="0.8", lw=0.8, label="noisy")
    ax.plot(cols, x[r], "k", lw=1.5, label="clean")
    ax.plot(cols, res["wiener"][r], label="Wiener")
    ax.plot(cols, res["wavelet"][r], label="Wavelet")
    ax.plot(cols, res["tv"][r], label=f"TV (λ = {params['tv']:g}σ)")
    ax.plot(cols, strong[r], label=f"TV, stronger (λ = {3 * params['tv']:g}σ)")
    ax.set_xlim(0, 255)
    ax.set_xlabel("column")
    ax.set_ylabel("intensity")
    ax.set_title(f"Row {r} profile: TV keeps the square's edges sharp but cuts the bump's peak; in 2D (above) the bump turns into terraces")
    ax.legend(fontsize=8, ncol=3)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "staircasing_profile.png", dpi=120)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results")
    out = Path(p.parse_args().out)
    out.mkdir(exist_ok=True)
    print("calibrating on", imden.CALIB)
    params, cal = calibrate(out)
    (out / "params.json").write_text(json.dumps(params, indent=2))
    print("chosen params:", params)
    print("benchmarking on", imden.TEST)
    df, agg = benchmark(out, params)
    tabs, mean = summary_tables(agg)
    pd.set_option("display.width", 200)
    print("\nPSNR (dB)\n", tabs["psnr"].round(2).to_string())
    print("\nSSIM\n", tabs["ssim"].round(3).to_string())
    print("\nmean over images\n", mean.round(3).to_string())
    with open(out / "summary.md", "w") as f:
        f.write("## PSNR (dB)\n\n" + tabs["psnr"].round(2).to_markdown() + "\n\n")
        f.write("## SSIM\n\n" + tabs["ssim"].round(3).to_markdown() + "\n")
    plot_summary(out, agg)
    plot_examples(out, params)
    plot_zooms(out, params)
    plot_staircase(out, params)


if __name__ == "__main__":
    main()
