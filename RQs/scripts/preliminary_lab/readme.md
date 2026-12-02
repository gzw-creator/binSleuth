# Preliminary study (Table 2)

Data: [Google Drive](https://drive.google.com/drive/folders/1k4lH2BTytur1PrcXvz_zgcW2Q7zOFkID?usp=drive_link), folder `/res/preliminary_lab/`.

Download that folder into local `RQs/res/preliminary_lab/`, including `prediction_light.jsonl`. Run from the repository root:

```console
conda activate binsleuth
python RQs/scripts/preliminary_lab/classify_data.py
```

The default input is `RQs/res/preliminary_lab/prediction_light.jsonl`, independent of the working directory. Output is `table2.csv` beside the script. Override paths with:

```console
python RQs/scripts/preliminary_lab/classify_data.py /path/to/prediction_light.jsonl --output-csv /path/to/table2.csv
```
