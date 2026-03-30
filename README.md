# binSleuth

**Binary Function Name Recovery**

## Quick Start

### 1. Create Conda Python Environment

```bash
conda create -n binsleuth python=3.11
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Download Dataset

Go to the `./dataset` directory and download the required datasets.

### 4. Model Training

Navigate to the `./train` directory to train the model.

### 5. Model Inference

Navigate to the `./infer` directory to perform model inference.

### 6. Code Compression & Decompilation (Optional)

Go to `./ctx_zip` to try code decompilation and compression.  
*Note: Only test data for functionality is provided here, see `./ctx_zip/datas/init_test.jsonl`.*

### 7. Evaluation

Go to `./eval`, configure `/mnt/data/care/binSleuth/eval/run_eval.sh`, and run the script to evaluate the results.