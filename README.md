# Task 2: Synthetic Data for Finger-Vein Presentation Attack Detection

Group topic: **pre-trained networks (frozen and fine-tuned) + k-NN**.

Question: can synthetic finger-vein images from a residual auto-encoder (AE) and a variational auto-encoder (VAE) replace or complement real images when training a PAD classifier? Datasets: PLUS, IDIAP (VERA), SCUT. Test images are always **real**.

## Scenarios (per test fold)

| Scenario | Training data | Size |
|---|---|---|
| BA | all 4 other folds, real | 100% |
| S1 / S2 | 2 / 1 random real fold(s) | 50% / 25% |
| S3 | S2's real fold + synthetic worth 1 fold | 50% |
| S4 | S2's real fold + synthetic worth 3 folds | 100% |
| S5 | synthetic only, worth 4 folds | 100% |

AE and VAE are always used **separately**. Metrics: APCER, BPCER, ACER (fake = attack class), pooled over the 5 test folds.

## Data (not included in this repo)

- Real data: `fvpad-data-menal` on Kaggle. 8866 images (IDIAP 440+440, PLUS 393+393, SCUT 3600+3600 pairs), grayscale, height 160 px, SCUT rotated to landscape. Subject-disjoint folds 1 to 5 in `metadata.csv`.
- Synthetic data: `imaging-project` on Kaggle (AE and VAE, 2048 genuine + 2048 fake per dataset). We apply the same preprocessing as for the real images.
- The data belongs to the course, so it is not uploaded here.

## What is in this repo

| File | Content |
|---|---|
| `notebooks/task2_*.ipynb` | all experiments |
| `results/*.csv` | raw error counts per run, and summary tables |
| `report/*.pdf` | written summaries of the results |

## How to run (Kaggle, GPU + Internet on)

1. Attach the two datasets above.
2. Run the **setup cell**: rebuilds the synthetic images (about 5 min), defines the folds logic and the training code.
3. Run an experiment:
   ```python
   run_grid("mobilenet_v2", 42, ["IDIAP", "PLUS", "SCUT"], mode="knn")   # fine-tune, then k-NN
   run_grid("mobilenet_v2", 42, ["IDIAP", "PLUS", "SCUT"], mode="own")   # fine-tune, own classifier
   print(summarize("mobilenet_v2", ["IDIAP", "PLUS", "SCUT"], mode="knn"))
   ```
   Networks: `mobilenet_v2`, `tinynet_a`, `squeezenet1_1`, `resnet18`, `vgg16`. Runs are saved after every fold, so an interrupted run can be resumed.
4. Download the `ft*_*.csv` files from the Output panel before the session ends (`/kaggle/working` is wiped when it ends).

## Methods

1. **Frozen features + k-NN:** ImageNet pre-trained network, last layer removed, k-NN with k = 5 (features standardised on the training set). 5 networks, 5 seeds.
2. **Fine-tuning + k-NN:** fine-tune, remove the last layer, k-NN on the fine-tuned features.
3. **Fine-tuning, own classifier:** the fine-tuned network decides (output above 0 = fake).

Fine-tuning settings (fixed in advance, no tuning on test data): all layers trained, Adam, learning rate 1e-4, binary cross-entropy, **3 epochs**, batch size 32, grayscale input copied to 3 channels, no augmentation, a **fresh network for every scenario and test fold**.

## Main results

- With real data every method is near perfect (ACER close to 0%), even with 25% of the real data.
- Synthetic data does **not** improve results.
- Training on synthetic data only (S5) works on IDIAP and PLUS (about 0%) but **fails on SCUT**, mostly by rejecting genuine fingers (high BPCER). AE data is usually more harmful than VAE data.
- MobileNetV2 is the most robust network. TinyNet-A is the most fragile: with fine-tuning + k-NN, SCUT S5 gives ACER 14.25% (AE) and 9.62% (VAE).
- Control: the S2 errors of the fine-tuned network on PLUS come mainly from too little training (3 epochs), not from too little data (with 6 epochs the error nearly disappears).

Full tables are in `report/`.

## Status

- [x] Frozen features + k-NN: 5 networks, 3 datasets, 5 seeds
- [x] Fine-tuning + k-NN: MobileNetV2, TinyNet-A (seed 42)
- [x] Fine-tuning, own classifier: MobileNetV2 (all datasets), TinyNet-A (SCUT)
- [ ] Fine-tuning for SqueezeNet, ResNet18, VGG16
- [ ] More seeds for the fine-tuning runs on SCUT
- [ ] AE + VAE combined training set (optional)

## Assumptions and open questions

- The synthetic files (`sample_0.png` ...) carry no subject or fold information, so we draw them at random from the pool of 2048 per class. It is unknown whether the generators saw the test subjects.
- On SCUT, S4 and S5 need more than 2048 synthetic images per class, so we use all 2048 (5536 and 4096 training images instead of 5760).
- k is fixed to 5 and not tuned.
- One wrong image is 0.23% (IDIAP), 0.25% (PLUS) and 0.03% (SCUT), so results on IDIAP and PLUS are noisy.
- Fine-tuning results are mostly single-seed (seed 42).

## Reference

Boulfoul, Propster, Vorderleitner, Uhl: *Finger Vein Spoof GANs: Are they really useful to enhance PAD training?*

