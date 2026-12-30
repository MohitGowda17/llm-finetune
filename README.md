# Fine-tuning a small LLM with LoRA

**Results:** not run yet. Paste the table from `src.compare` here.

`data/raw/qa.jsonl` holds **toy arithmetic data** to test the pipeline. Replace it with your own,
one `{"question": ..., "answer": ...}` per line (500-2,000 rows).

## Kannada + English
Add `lang` (`en`/`kn`) and, for translated pairs, a shared `group` id:
```json
{"question": "What is the capital of Karnataka?", "answer": "Bengaluru", "lang": "en", "group": "q001"}
{"question": "ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ ಯಾವುದು?", "answer": "ಬೆಂಗಳೂರು", "lang": "kn", "group": "q001"}
```

## Run on Colab or Kaggle (GPU on)
```bash
pip install -r requirements.txt     # requirements-unsloth.txt if use_unsloth: true
export CUDA_VISIBLE_DEVICES=0       # Kaggle may give two GPUs
python -m pytest -q
python -m src.data
python -m src.evaluate --name baseline
python -m src.train --run run1
python -m src.evaluate --name run1 --adapter outputs/run1/adapter --split val
```
Restart the session if pip asks. Copy `outputs/` to Drive (or download it) before the session ends.

## 4-week plan
| Week | Work | Commit |
|---|---|---|
| 1 | Choose the task, collect data, `src.data` | data and splits (only if you may share the data) |
| 2 | Baseline on test | `results/baseline_*` |
| 3 | 2-3 runs (`--lr`, `--epochs`), pick the best on **val** | `results/run*` |
| 4 | Test the chosen run once, `src.compare`, model card | final table |

Week 4:
```bash
python -m src.evaluate --name run1 --adapter outputs/run1/adapter
python -m src.compare --run run1
```

## Rules
- Do not tune on the test set. Do not change the seed or split fractions after the baseline.
- Adding data changes the test file, so re-run the baseline (`compare` checks this).
- The same seed can still give slightly different GPU results.

## Limitations
Exact match and token F1 suit short answers. Long or free-form answers need a rubric or human review.
Both metrics ignore symbols, so "-5" matches "5". Change src/metrics.py for signed or decimal numbers.
