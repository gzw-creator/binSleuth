# RQ3: Project-level five-fold split

## Reproduce Tables 5 and 8

Data: [Google Drive](https://drive.google.com/drive/folders/1k4lH2BTytur1PrcXvz_zgcW2Q7zOFkID?usp=drive_link), cloud folder `/res/RQ3/`. Experiment data under `RQs/res/` are distributed separately through Google Drive.

Download `/res/RQ3/` into local `RQs/res/RQ3/`, preserving the method directories `BLens/`, `Binsleuth/`, `hext5/`, `symgen-O/`, and `symgen-R/`. Each directory directly contains `k1_prediction_light.jsonl` through `k5_prediction_light.jsonl`.

Run from the repository root:

```console
conda activate binsleuth
python RQs/scripts/RQ3/generate_tables.py
```

The default input directory is `RQs/res/RQ3/`, resolved independently of the working directory. To use another data location:

```console
python RQs/scripts/RQ3/generate_tables.py --input-dir /path/to/RQ3
```

The script prints five-fold test counts by optimization level and both result tables, then saves `table5.csv` and `table8.csv` beside the script. F1 is calculated from pooled TP/FP/FN within each fold and optimization level. Table 5 reports the mean and sample standard deviation across five folds; Table 8 reports individual fold scores. Sample IDs, labels, and optimization levels are checked for consistency across methods.

## Split projects

Input directories must contain project subdirectories, for example `bins/x86_64/O0/<project>/<binary>`. Run from the repository root:

```console
conda activate binsleuth
python RQs/scripts/RQ3/prepare_folds.py \
  --binary-root /path/to/bins/x86_64/O0 /path/to/bins/x86_64/O1 /path/to/bins/x86_64/O2 /path/to/bins/x86_64/O3 \
  --output-dir RQs/res/RQ3/folds --seed 42
```

Versions and optimization levels of a project remain together. Each project is held out once, and test-project counts differ by at most one. The script only splits projects; it does not decompile binaries or adapt baseline inputs.

Output: `project_folds.json` records the assignment and original project-directory names. Each `k1/`–`k5/` directory contains `train_projects.txt` and `test_projects.txt`. Lists use version-normalized project names. Use an empty output directory.

## Continue data construction

Use [data_gen](../../../data_gen/readme.md) to build NoCtx from the selected x86_64 projects across O0–O3. Decompile once, then reuse those records for each fold. For example:

```console
python data_gen/build_dataset.py \
  --bin-root /path/to/bins/x86_64 --arch x86_64 \
  --output /path/to/noctx --contexts 0

python data_gen/prepare_dataset.py \
  --input /path/to/noctx \
  --train-projects RQs/res/RQ3/folds/k1/train_projects.txt \
  --test-projects RQs/res/RQ3/folds/k1/test_projects.txt \
  --output-dir /path/to/datasets/k1 --threshold 0.95
```

Repeat the second command for k2–k5. Input records must cover the same projects as the split. Filtering runs independently for each fold; do not apply a separate 9:1 split first. Continue with the NormalCtx and CtxZip construction steps in `data_gen`, using the retained fold targets. Train on each fold's training projects and evaluate on its held-out projects.

## Public baselines

- [SymGen](https://github.com/OSUSecLab/SymGen): SymGen-O uses Ghidra; SymGen-R uses IDA.
- [HexT5](https://github.com/USTC-TTCN/hext5)
- [BLens](https://github.com/lmu-plai/blens)

Follow these repositories for baseline data preparation, training, and inference, using the same project folds.
