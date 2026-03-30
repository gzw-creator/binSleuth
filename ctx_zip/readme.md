# Instructions

1. Edit the `run_compression.sh` file and modify the following parameters as needed:
   - `INPUT_DIR`: Input directory
   - `BUDGETS`: Compression budgets
   - `MODELS`: Model names
   - `GPU_NUM`: Number of GPUs to use
   - `GPU_MEM_THRESHOLD`: GPU memory threshold per card

2. Run the following command to start compressing the pseudocode:
   ```bash
   bash run_compression.sh
   ```

3. The compression results will be generated in the `./outputs` directory. You can check the results there.

4. Run the following command to generate the final file:
   ```bash
   python gen_prompt.py
   ```