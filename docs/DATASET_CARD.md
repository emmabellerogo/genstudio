# Dataset Card: MNIST as used in GenStudio

## Summary

| | |
|---|---|
| Content | 70,000 grayscale 28x28 images of handwritten digits 0-9 |
| Obtained via | `torchvision.datasets.MNIST` (torchvision 0.19.1) |
| Original authors | Y. LeCun, C. Cortes, C. J. C. Burges, built from NIST handwriting collections |
| Licence | Commonly distributed as CC BY-SA 3.0. **Not verified here**; confirm with the source before redistribution |
| In this repository | Not committed. Cached in `data/` (git-ignored) |

The authorship and NIST origin come from the published MNIST description, not
from anything checked in this repository.

## Splits

| Split | Size | Source | Used for |
|---|---|---|---|
| Train | 55,000 | Official training set, seeded random split (seed 42) | Fitting both models |
| Validation | 5,000 | Same split | Checkpoint selection (and VAE early stopping) |
| Test | 10,000 | Official test set | 32 reconstruction examples for the VAE gallery; FID/IS reference (completed 10,000-image evaluation). Never used for training or selection |

Code: [api/mnist_data.py](../api/mnist_data.py).

## Preprocessing

| Stage | Transformation |
|---|---|
| Loading | `ToTensor()`: float32 `[1, 28, 28]` in [0, 1]; no augmentation or normalisation |
| VAE | Values used directly as soft Bernoulli targets (not binarised) |
| DDPM | Rescaled to [-1, 1] inside the model code |
| Evaluation | Rounded to 8 bits and repeated to three channels; torch-fidelity resizes to 299x299 |
| User uploads (not part of the dataset) | EXIF orientation, transparency compositing, grayscale, optional inversion, square padding, bilinear resize to 28x28; no cropping or centring |

Labels are not used by either model.

## Intended use and limits

- Suitable for teaching and small-scale comparison of generative models.
- Digits are isolated, centred and size-normalised. Results say nothing about
  general handwriting, other scripts, natural images or real documents.
- No analysis of class balance, writer demographics or coverage of writing styles
  was carried out in this project. Do not assume the data represents any
  population's handwriting.
- MNIST is widely studied; good numbers on it are weak evidence about harder data.

## Personal data

The images are of handwritten digits and carry no names or identifiers in the
form used here. Handwriting comes from real people; this project makes no attempt
to link images to writers.

## Other data in the system

| Data | Handling |
|---|---|
| Generated samples | Hash, settings, signed manifest and a preview of at most 14x14; publicly readable |
| Uploaded images | SHA-256 only, not publicly readable. A hash still lets someone holding the same file confirm it was uploaded |
| Legacy template shapes | Synthetic, regenerated from stored parameters by [shared/data.py](../shared/data.py); not used by the GenStudio models |
