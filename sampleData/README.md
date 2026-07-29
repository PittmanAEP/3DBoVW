# Pard3 OE sample data — quick start

This folder contains 3D whole FOV `.tif` volumes for trying the Step 2 classification pipeline. These files were **not** produced by Step 1 segmentation: there are no Cellpose masks or Step 1 metadata folders.

Because of that, you must run a one-time layout step before classification.

## Prerequisites

From the repository root, create and activate the conda environment:

```bash
conda env create -f environment_bovw.yml
conda activate 3d-bovw
```

(Optional) verify imports:

```bash
python Step2_Classification/Step2ClassifyCrops.py --test-env
```

## Step 1 — Prepare the folder layout

Step 2 normally expects a Step 1 output tree with an `allch_positiveCells/` subfolder. Use `--init-from-images` to build that layout from the raw crops in this directory:

```bash
python Step2_Classification/Step2ClassifyCrops.py --init-from-images sampleData/Pard3_OE_files
```

This copies all `.tif`/`.tiff` files into:

`sampleData/Pard3_OE_files_for_classification/allch_positiveCells/`

The script prints the exact path when it finishes. You only need to run this once (or again if you add or replace images in `Pard3_OE_files`).

## Step 2 — Run classification

Point Step 2 at the prepared dataset root (not at `Pard3_OE_files` itself):

```bash
python Step2_Classification/Step2ClassifyCrops.py \
  --image-path sampleData/Pard3_OE_files_for_classification \
  --user-inputs-json sampleData/Pard3_OE_files/user_inputs_sample.json
```

Results are written under a new `Classify_*` folder inside `Pard3_OE_files_for_classification/`. When the run completes, a Streamlit review app is generated in that folder’s `StreamAppClass/` subfolder.

## Sample settings (`user_inputs_sample.json`)

The bundled JSON is tuned for this dataset:

- **`useSegmentationMasks`: `false`** — no segmentation masks are present.
- **`classNames`**: four groups combining genotype and Netrin condition:
  - `Control preNetrin` — e.g. `Control_OE1_Pos0_t000_preNetrin_ch0.tif`
  - `Control postNetrin` — e.g. `Control_OE1_Pos0_t006_postNetrin_ch0.tif`
  - `Par3OE preNetrin` — e.g. `Par3OE_OE1_Pos4_t000_preNetrin_ch0.tif`
  - `Par3OE postNetrin` — filenames with both `Par3OE` and `postNetrin`

  Each class name is split into tokens (on `_`, `-`, or spaces); **all** tokens must appear in the filename. Using four names avoids ambiguity — a name like `Control` alone would match both pre- and post-Netrin files.
- **`transferFiles`: `false`** — results stay in the output folder next to the data.

Other parameters match the defaults in `Step2_Classification/user_inputs_classification.json`. See the `_help` block in either JSON file for parameter descriptions.

## Typical workflow (full pipeline)

If you have raw microscopy volumes instead of pre-cropped cells, run Step 1 segmentation first and then Step 2 on that output — you do **not** need `--init-from-images` in that case.

## Data Attribution

The Pard3 sample images were acquired by Christophe Laumonnerie. If you use this data, please cite:

> Laumonnerie, C., Shamambo, M., Stabley, D.R., *et al.* Siah2 antagonism of Pard3/JamC modulates Ntn1-Dcc signaling to regulate cerebellar granule neuron germinal zone exit. *Nat Commun* **16**, 355 (2025). [https://doi.org/10.1038/s41467-024-55400-w](https://doi.org/10.1038/s41467-024-55400-w)