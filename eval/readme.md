# Evaluation

Run from the repository root:

```console
conda activate binsleuth
python -m nltk.downloader averaged_perceptron_tagger_eng wordnet omw-1.4
python eval/calc_score.py \
  --input /path/to/test_pre.jsonl --output /path/to/test_light.jsonl \
  --device cpu --batch-size 64
```

Use `--device cuda:0` for GPU VarCLR scoring. The first full evaluation downloads the public VarCLR-CodeBERT checkpoint into `eval/saved/`; `--varclr-cache` changes this directory. Use `--varclr-model-path /path/to/varclr_bert` for existing local weights. The CodeBERT tokenizer must also be available locally or downloaded on first use. SentencePiece uses the supplied `segmentation_model/segmentation.model`; synonym matching uses `CodeWordNet/word_cluster.json`.

Input requires string fields `ground-truth` and `prediction`. The light output contains cleaned names and `tp`, `fp`, `fn`, `bleu`, `rouge_l`, `varclr`. Available `id`, `proj`, `arch`, `opt`, `input_tokens`, `code_tokens`, and `user_tokens` metadata are retained unchanged before the names and scores. Code and instructions are excluded; token fields are never renamed or inferred. Default output for `test_pre.jsonl` is `test_light.jsonl`.

BLEU and ROUGE-L use Hugging Face `evaluate` (`bleu` and `rouge`). Scores are computed per prediction/reference pair on preprocessed name tokens; BLEU uses `smooth=True`. The first run downloads the metric modules.

Compression stage timings, `compress_time_sec`, `inference_time_sec`, and `end_to_end_time_sec` are preserved when present in predictions. `output` is accepted as the ground-truth field for shared-inference results.
