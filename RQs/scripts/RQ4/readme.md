# RQ4: General-model comparison (Fig. 3)

Data: [Google Drive](https://drive.google.com/drive/folders/1k4lH2BTytur1PrcXvz_zgcW2Q7zOFkID?usp=drive_link), folder `/res/RQ4/`.

Download that folder into local `RQs/res/RQ4/`, placing the scored JSONL files directly in that directory. Run from the repository root:

```console
conda activate binsleuth
python RQs/scripts/RQ4/draw.py
```

The default input is `RQs/res/RQ4/`, independent of the working directory. Output is `general_llm_mult_arch.pdf` beside the script. Override paths with:

```console
python RQs/scripts/RQ4/draw.py -i /path/to/RQ4 -o /path/to/fig3.pdf
```

Records contain `arch`, `tp`, `fp`, `fn`, `bleu`, `rouge_l`, and `varclr`. API group filenames use `<model>-<NoCtx|CtxZip>-<ZeroShot|FewShot>_light.jsonl`; the local-model group is `BinSleuth_light.jsonl`. Plotting uses supplied scores and does not invoke models or APIs.
