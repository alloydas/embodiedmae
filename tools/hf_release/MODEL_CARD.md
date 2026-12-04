---
license: apache-2.0
library_name: pytorch
tags:
- plant-phenotyping
- point-cloud
- 3d-reconstruction
- multimodal
- masked-autoencoder
- agriculture
---

# CropCode: inference models

Models from the CropCode paper for sorghum and maize. Each model reads a photograph, a depth image and a point
cloud of a plant (any one of them is enough) and writes the plant's point cloud and its procedural parameters:
plant height, leaf count and one record per leaf. This repository holds the six models meant for use, sample
inputs for each, and a short script that runs them. Training and evaluation code:
<https://anonymous.4open.science/r/CropCode>.

## Models

| model | species | what it does | epoch |
|---|---|---|---|
{{MODELS}}

All models are ViT-Base (114 M parameters, fp32 safetensors, 457 MB each). The `-generalist` models work on a
single isolated plant. The `-row` models reconstruct the centre plant of a crop row with its neighbours in view.
The `-field` models are the row models fine-tuned on field rows of real plants.

## Quick start

```bash
pip install -r requirements.txt
python inference.py --list
python inference.py --model sorghum-generalist --sample samples/sorghum/plant_Sorghum_10756 --source rgb
python inference.py --model maize-field --sample samples/maize/field_0204_row0936_stop06
```

`--source all` shows the model every stream at the masked ratio it was trained with; `--source rgb`, `depth` or
`pc` gives it that stream alone. The script writes `pred_cloud.ply` (metres, centred like the input cloud),
`recipe.json` (the procedural parameters) and `summary.json` (Chamfer distance, height and leaf count against the
truth when the sample has it).

## Samples

One isolated plant, one simulated crop row and one field stop per species, all from held-out test plants.

| species | kind | folder | item | models |
|---|---|---|---|---|
{{SAMPLES}}

Each sample folder holds:
- `inputs.npz`: the tensors the model reads, written by the training loaders. `rgb` (3, 224, 224) is
  ImageNet-normalised with the plant on black; `depth` (1, 224, 224) is the encoded depth, 0 for background; `pc`
  (N, 3) is the cloud centred and scaled to the unit sphere; `scale` gives metres per unit. When known, the
  truth: `gt_pc` (the target plant's cloud in the same frame), `height_m` and `leaves`.
- `raw/`: the original files of the item (photograph, depth image, point clouds, the parameter file or plant table).
- `input_rgb.png` and `preview.png` (input photo, depth and the predicted procedural model).
- `reference/<model>__<source>/`: the outputs of `inference.py` on CPU with seed 0, to check a setup against. A
  rerun gives the same numbers; the clouds can differ in the last float digits (a few micrometres) with the
  number of CPU threads.

To run a model on your own data, prepare `inputs.npz` the same way. The loaders in the code repository
(`sorghum_dataset_4m.py`, `maize_dataset_4m.py`, `row_dataset.py`, `eval/real_rows.py`) do the conversion. The
procedural parameters are never an input: the script passes zeros in their place.

## Reference results on the samples

Chamfer distance in 1e-4 m^2 against the truth cloud, height in metres and leaf count as predicted / true.
Rows: all three streams in, and for the isolated plants each stream alone. Full table:
`samples/reference_results.csv`. These are single items, not benchmark numbers; the paper reports the test sets.

| species | kind | model | input | Chamfer | height | leaves |
|---|---|---|---|---|---|---|
{{RESULTS}}

## Notes

- Reconstruction with `--source all` runs in the masked regime the models were trained in (80 % of tokens hidden,
  seeded by `--seed`). Different seeds give slightly different clouds.
- The sorghum models read photographs at the brightness they were trained on; the loaders handle this, and the
  samples are stored that way.
- The sorghum field model reads a leaf count from its leaf slots (slots longer than 5 cm). The other sorghum
  models write 24 leaf slots and derive the count from the stem length, as in the simulated plants.
- Synthetic training data: 15,000 procedurally generated plants per species, ten views each. Field rows: real
  plants (maize: 520 scanned plants; sorghum: 51 scans), split by plant for fine-tuning and testing.

## License

The models, code and samples in this repository are released under the Apache License 2.0 (`LICENSE`).

`SHA256SUMS` lists a checksum for every file.
