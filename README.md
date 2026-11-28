# Classical Image Denoising Benchmark

This benchmark compares three classical ways to remove additive Gaussian noise from greyscale images:

| method | idea | where it works |
|---|---|---|
| **Wiener filter** | Shrink each Fourier component by `S / (S + σ²)`, so components where noise dominates are suppressed | frequency domain, global |
| **Wavelet thresholding** (BayesShrink) | Transform to wavelet coefficients, soft-threshold the small, noisy ones, transform back | multiscale, local |
| **Total Variation** (ROF) | Find the image closest to the noisy one that has the smallest total gradient | spatial, edge-preserving |

Each method is scored with **PSNR** and **SSIM** on six standard test images at three noise levels. The results are then explained, including where the usual textbook story holds and where it doesn't.

## Data and protocol

- **Test images** (bundled with scikit-image, converted to greyscale in [0, 1]): `camera`, `astronaut`, `coins`, `chelsea` (cat), `brick`, `grass`. These cover piecewise-smooth scenes, a mix of fur and edges, and two strong textures.
- **Noise:** additive white Gaussian with σ ∈ {10, 25, 50} on the 0–255 scale. No clipping. Three noise draws per image and σ, averaged.
- **Noise level known:** all three methods are given the true σ, so they compete on the denoising itself and not on noise estimation. A MAD estimator (`imden.mad_sigma`) is included and estimates σ = 25 as about 25.7 on `camera`.
- **No tuning on test images.** The two free parameters (TV strength and Wiener PSD smoothing) were chosen once by grid search on three **separate** calibration images (`moon`, `gravel`, `coffee`, centre-cropped to 256×256). The same values are then used for every test image and σ. See `results/calibration.csv`.
- **Reference only:** *Wiener (oracle PSD)* uses the clean image's power spectrum. It isn't a practical method. It shows how much the practical Wiener filter loses by having to estimate the spectrum.

## Methods in detail

**Wiener** (`imden/wiener.py`). The image is mirror-extended to avoid wrap-around edges, then transformed with the FFT. The noisy power spectrum `P_y` is smoothed with a Gaussian (width 8 frequency bins, calibrated) and the signal spectrum is estimated as `max(P_y − σ², 0)`. The gain is `H = max(P_y − σ², 0) / P_y`. This is a single global, stationary filter.

**Wavelet** (`imden/wavelet.py`). `sym8` wavelet, 4 levels, soft thresholding. **BayesShrink** sets a separate threshold for each detail subband, `T = σ² / σ_x`, where `σ_x² = max(var(subband) − σ², 0)`. This gives busy subbands a low threshold and nearly-empty subbands a high one. A VisuShrink (universal threshold) option is included but over-smooths. On `camera` at σ = 25 it reaches 24.5 dB against 27.6 dB for BayesShrink.

**Total Variation** (`imden/tv.py`). Solves the ROF problem `min_u ½‖u − f‖² + λ·TV(u)` with Chambolle's (2004) dual projection algorithm, written from scratch. It is checked against scikit-image's implementation in the tests. The calibrated strength is `λ = 1.0·σ`.

**Metrics** (`imden/metrics.py`). PSNR = `10 log₁₀(1 / MSE)`. SSIM uses a Gaussian window with σ = 1.5, following Wang et al. (2004).

## Results

Run `python run_benchmark.py` to regenerate everything (about 3 minutes).

### Mean over the six images

| σ | Noisy | Wiener | Wavelet | TV | Wiener (oracle) |
|---|---|---|---|---|---|
| **PSNR (dB)** | | | | | |
| 10 | 28.14 | 32.11 | **32.17** | 31.72 | 33.42 |
| 25 | 20.18 | 27.74 | 27.43 | **27.75** | 28.95 |
| 50 | 14.16 | 25.01 | 24.61 | **25.21** | 26.18 |
| **SSIM** | | | | | |
| 10 | 0.681 | 0.855 | 0.865 | **0.891** | 0.881 |
| 25 | 0.373 | 0.733 | 0.738 | **0.787** | 0.775 |
| 50 | 0.182 | 0.625 | 0.631 | **0.688** | 0.684 |

![summary](results/summary.png)

### Per image at σ = 25 (PSNR dB / SSIM)

| image | Wiener | Wavelet | TV |
|---|---|---|---|
| camera | 27.52 / 0.646 | 27.63 / 0.682 | **28.61 / 0.773** |
| astronaut | 27.44 / 0.688 | 27.73 / 0.722 | **28.73 / 0.839** |
| coins | 25.96 / 0.638 | 26.08 / 0.671 | **27.11 / 0.764** |
| chelsea | **29.76 / 0.764** | 29.59 / 0.762 | 29.43 / 0.756 |
| brick | **31.77** / 0.857 | 30.06 / 0.811 | 30.16 / **0.918** |
| grass | **23.96 / 0.804** | 23.46 / 0.781 | 22.48 / 0.671 |

All 18 image–σ combinations are in `results/summary.md` and `results/benchmark_per_image.csv`.

![per image](results/per_image_vs_wavelet.png)

### Visual comparisons

![camera example](results/example_camera_s25.png)

The bottom row is the **method noise**: what each method subtracted from the noisy image. Ideally it is pure noise. Edges and outlines in it are image detail the method removed by mistake.

![zoom crops](results/zoom_crops.png)
![staircasing](results/staircasing_profile.png)

## Why the methods differ

**Total Variation wins on piecewise-smooth images and keeps edges.** On `camera`, `astronaut` and `coins` it is 1–1.5 dB ahead at σ = 25 and 50, with a much higher SSIM. The TV penalty grows with the *total* amount of change, not its square. A sharp edge therefore costs no more than a gentle slope of the same height, so TV removes small noisy wiggles and leaves large jumps alone. In the method-noise images, TV's residual has the fewest edge outlines.

**…but it produces staircasing and wipes out texture.** The same penalty prefers flat regions, so smooth gradients become patches of constant grey separated by small steps. This is the cartoon look on the smooth bump in the synthetic test and in the astronaut's helmet and the cat's face. TV also cuts the peak of smooth features (contrast loss), which gets worse as λ grows. Fine texture looks like noise to TV. On `grass` it is the worst method at every σ, up to 2.3 dB behind Wiener at σ = 10, and the grass crop from `camera` comes out almost flat.

**Wiener blurs where the image isn't stationary.** A single global filter has to use one gain per frequency for the whole image. High frequencies are mostly noise in the flat sky but carry the edges and the fur, so the filter cuts them everywhere. The result is a soft image with grainy residue left in flat areas, and the method-noise image shows the outline of the camera and the man. The cat's fur in the zoom crops comes out visibly smeared.

**…yet Wiener does best on stationary textures.** This goes against the usual expectation that Wiener blurs fine texture. On `brick` and `grass` it has the best PSNR at every σ, by up to 1.7 dB on `brick`. These textures repeat across the whole image, so their power sits in specific frequency bands, the global spectrum estimate captures them, and the filter keeps exactly those bands. Wiener blurs texture that is *local and irregular*, like the fur, not texture that fills the frame.

**Wavelets sit in between.** Wavelets are localised in both space and frequency, so a large coefficient at an edge survives even in a subband that is otherwise noise. The wavelet method is strongest at low noise (best mean PSNR at σ = 10). At high noise it leaves ringing and small blotches near edges, which are visible around the square in the synthetic test and in the zoom crops.

**PSNR and SSIM disagree, and both are informative.** TV has the best SSIM in 12 of the 18 cases but the best PSNR in only 7. On `brick` at σ = 25 it is 1.6 dB behind Wiener in PSNR yet has the higher SSIM. SSIM rewards clean flat regions and well-placed edges, so it penalises Wiener's leftover grain and blur more than TV's flattened texture. PSNR counts every pixel's squared error equally, so the texture TV loses costs it a lot.

**The practical Wiener filter loses 1.2–1.3 dB to the oracle** at every noise level. That is the cost of estimating the signal spectrum from the noisy image. With the true spectrum, Wiener has the best mean PSNR at every σ, though TV still edges it on a few piecewise-smooth images at high noise. Classical Wiener is limited by spectrum estimation, not by the filter itself.

### Summary

| image content | best choice |
|---|---|
| flat regions + sharp edges (`camera`, `coins`, `astronaut`) | Total Variation |
| repeating, full-frame texture (`brick`, `grass`) | Wiener |
| mixed fur, edges and gradients (`chelsea`) | all three within 0.7 dB; Wavelet or Wiener |
| low noise, unknown content | Wavelet (BayesShrink), the safest all-rounder |

## Layout

```
imden/
  data.py      image loading, noise, synthetic bump + square test image
  wiener.py    practical Wiener filter, oracle Wiener
  wavelet.py   BayesShrink / VisuShrink soft thresholding, MAD noise estimate
  tv.py        Chambolle ROF solver, TV norm, ROF energy
  metrics.py   PSNR, SSIM
run_benchmark.py   calibration, benchmark, tables and figures
tests/             unit tests
results/           generated figures and tables
```

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
python run_benchmark.py
```

## Possible extensions

- Estimate σ with `mad_sigma` instead of passing the true value.
- Cycle-spinning (translation-invariant) wavelets to reduce ringing.
- TGV (total generalised variation), which removes staircasing by also penalising second derivatives.
- Compare with a modern baseline such as BM3D or non-local means.
