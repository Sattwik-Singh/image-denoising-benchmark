# Image denoising benchmark: Wiener, Haar wavelet and total variation

Compares three classical denoisers written from scratch (NumPy and Pillow only):
- Local Wiener filter (window sizes 3, 5, 7, 9).
- Haar wavelet soft-thresholding with cycle spinning (threshold = c x sigma).
- Total variation denoising (ROF model, Chambolle dual projection, 60 iterations).

Test images are matplotlib's bundled sample images, converted to grayscale: a photograph (256 x 256 crop), an MRI slice (256 x 256) and a terrain height map (88 x 120). Gaussian noise is added with sigma = 10, 25 and 50 (pixel range 0-255).

Each method has one parameter chosen from a small grid by best mean PSNR on the same images, so these numbers are optimistic for every method in the same way. SSIM uses an 11 x 11 Gaussian window (sigma 1.5) computed by hand, which is not the default scikit-image SSIM, so the values are not directly comparable with it.

Results from `run_output.txt` (seed 7, averaged over the 3 images):

| Noise sigma | Method | Best param | PSNR (dB) | SSIM |
|---|---|---|---|---|
| 10 | noisy input | - | 28.65 | 0.650 |
| 10 | Wiener | 3 | 32.06 | 0.781 |
| 10 | Haar cycle-spin | 1.0 | 31.76 | 0.767 |
| 10 | TV | 5 | 32.40 | 0.787 |
| 25 | noisy input | - | 20.81 | 0.340 |
| 25 | Wiener | 5 | 26.66 | 0.604 |
| 25 | Haar cycle-spin | 1.5 | 26.27 | 0.586 |
| 25 | TV | 20 | 27.43 | 0.646 |
| 50 | noisy input | - | 15.09 | 0.158 |
| 50 | Wiener | 7 | 23.20 | 0.472 |
| 50 | Haar cycle-spin | 1.5 | 22.72 | 0.430 |
| 50 | TV | 40 | 23.91 | 0.528 |

TV gave the best PSNR and SSIM at every noise level in this run.

Run it (needs NumPy, Pillow and matplotlib for the bundled sample images):

```
pip install numpy pillow matplotlib
python3 image_denoising.py
```
