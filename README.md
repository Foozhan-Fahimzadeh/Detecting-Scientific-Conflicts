# Detecting Scientific Conflicts

Assignment 1 compares direct zero-shot and structured one-shot prompts using three paper pairs. [PAPERS.md](PAPERS.md) has the bibliography, full-text PDF links, and evidence to retrieve in the later assignments. The three reference labels are in [gold/](gold/). The [two-page report](output/pdf/report.pdf) contains the prompts and evaluation.

## Reproduce the experiment

The run uses Python 3.9 or later and the CPU build of llama.cpp. The experiment ran on Windows with Python 3.9 and the model ran locally without an API account. The model download is about 2.1 GB.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=llama-cpp-python -r requirements.txt
curl.exe -fL -o qwen2.5-3b-instruct-q4_k_m.gguf https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf
.\.venv\Scripts\python.exe run_experiment.py --model qwen2.5-3b-instruct-q4_k_m.gguf --output reproduced
```

The script downloads and caches the six PDFs on the first run. It extracts relevant sections and normalizes PDF line wraps and ligatures. For each pair, both prompts see identical paper text. The model receives no gold labels or prior answers. Both prompts use the same category definitions, JSON schema, model, and decoding settings. The structured prompt adds evidence-comparison instructions and one fictional worked example. Both strategies use the same one-retry policy for an incomplete or ill-formatted response. The prompt strings and extraction anchors are in [run_experiment.py](run_experiment.py).

[outputs/](outputs/) contains the recorded model outputs and run metadata. A rerun writes six prediction files and `run.json` in the requested output directory. Compare the input hashes in both metadata files to verify text consistency. Model outputs can vary across platforms or runtime builds. To explore abstract-only inputs with the same final prompts, add `--input abstracts` and choose a separate output directory.

The recorded model file's SHA-256 is `626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d`.
