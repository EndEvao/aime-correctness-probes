# Study design and reproduction

## Problems, generation and grading

The run covers 117 distinct prompts drawn from the pinned AIME sources listed in `common.py`. Of the 120 nominal 2022–2025 contest slots, the source contains 14 problems for 2023-I, and two entries failed the strict numeric-reference rule. All 117 selected problems are therefore already in the strict subset. Fourteen AIME problem IDs appeared in the dataset-selection run. These were sampled again for the main run with a higher token cap. Cross-validation holds problems out of predictor training. Prior exposure of the underlying language model to public contest material was unmeasured. [Main configuration](configs/aime_v1.yaml) · [Development configuration](configs/aime_omni_test.yaml)

Each problem received eight samples from Qwen/Qwen3-4B in thinking mode, at temperature 0.6, top-p 0.95 and top-k 20. The cap was 38,912 generated tokens. vLLM generated token IDs in bf16 on A100 SXM4 80GB hardware. Hugging Face replay on those IDs supplied hidden states and raw token log-probabilities. Batch scheduling can change sampled IDs on a fresh run. [Environment and counts](results/aime_v1/merge_check.json)

The deterministic grader compared the extracted final answer with the numeric reference. All 30 capped attempts counted as incorrect. The initial pass gave 659 correct. Two nested boxed expressions needed the inner answer extracted, on 2022-II-2 attempt 7 and 2023-II-9 attempt 2. The corrected pass gave 661 correct and zero disagreements with math-verify under the same cap rule. This checks answer extraction and equivalence against the supplied reference. It does not independently validate each source answer or each reasoning step. [Grading tests](tests/test_grade.py) · [Final grade report](results/aime_v1/grade_report.json)

## Prediction and uncertainty

Five outer folds group attempts by problem and balance problem-number bands. Inner grouped validation chooses regularization for TF-IDF logistic regression and the layer and regularization for the linear activation probe. Selection optimizes mean validation AUROC across attempts. A probe explicitly optimized to rank siblings would be a different experiment. Each reported score is out of fold. The across-attempt metric averages AUROC over the five test folds. The within-problem metric averages the chance that a correct sibling outranks an incorrect sibling, counting ties as half. Intervals use 2,000 paired resamples of problems within outer folds, seed 0, with fitted predictions held fixed. Training and generation variability are outside these intervals. [Evaluation](analyse/evaluate.py) · [Predictors](analyse/methods.py)

The checkpoint plan designates the within-problem probe-minus-text comparison at 2,000 tokens as primary. Reasoning steps end at tokens containing a blank line. Only attempts still eligible at the checkpoint enter its analysis. The last completed step at 2k was a median of 33 tokens before the budget. Excluding capped attempts leaves 905 attempts and 39 mixed problems there, with a paired difference of −0.087 [−0.212, +0.035]. At the late position 27 attempts lack the marker and three capped attempts have it. Late eligibility therefore differs from simply excluding all capped attempts. [Checkpoint selection](analyse/checkpoints.py) · [Late position rules](collect/capture.py)

The compact attempt audit records identifiers, correctness, cap status and three boundary flags. The match flag compares the last extracted boxed answer anywhere in the late prefix to the attempt’s own eventual extracted answer. It says nothing about whether that answer is correct. With local trace and label files, regenerate the audit with `python export_audit.py data/aime_v1 results/aime_v1/attempt_audit.csv`. The release omits contest texts, generated traces, model weights and activation arrays.

## Secondary analyses and pilot

* At the late position, length alone scored 0.679 within problems. The paired interval for adding the probe to TF-IDF spans zero [−0.046, +0.062]. Masking numbers and boxes gave 0.793 for text, close to its original 0.794. These controls leave other semantic and stylistic cues available. [Follow-ups](results/aime_v1/replay_pre_answer/followups.md)
* Providing the problem statement to the text arm was a follow-up after inspecting checkpoint results. At 2k, mean token log-probability from replay reached 0.760 across attempts and 0.482 within problems. The other checkpoints, input variants and cap exclusions are secondary comparisons with pointwise intervals. [Problem-text results](results/aime_v1/problem_text/table.md)
* The MATH-500 pilot produced 770 correct attempts out of 800. Only eight problems had both outcomes at the late position. The generation-versus-replay check compared 66,486 matched rows. Its minimum cosine similarity was 0.99699, below the preset threshold of 0.999. The study accepted replay after inspecting the discrepancies. Generation-time capture and replay were compared in the Hugging Face pilot. The main vLLM run has replay activations only. [Pilot scores](results/pilot_v1/replay_pre_answer/table.md) · [Replay check](results/pilot_v1/replay_check.json)

## Reproduction levels

The README verifier rebuilds published metrics directly from saved scores. To inspect or modify the full pipeline, install `requirements.txt` in a Python 3.11 analysis environment and run `python -m pytest -q tests`. For a new main-study collection use a separate Linux CUDA environment with `requirements-vllm.lock.txt`. The following entry points generate **new** sampled data. Use a separate working copy for a new experiment because the analysis commands write to the run's results directory.

```sh
python -m collect.generate_vllm --config configs/aime_v1.yaml
python -m collect.generate --config configs/aime_v1.yaml --from-tokens
python -m collect.merge --config configs/aime_v1.yaml
python -m collect.grade --config configs/aime_v1.yaml
python -m analyse.report --config configs/aime_v1.yaml --position pre_answer
python -m analyse.baselines --config configs/aime_v1.yaml --position pre_answer
```

For checkpoint refitting, the loader expects a copy of the merged replay index under `activations/aime_v1/_full_index/index.parquet`. Run `python -m analyse.checkpoints select --config configs/aime_v1.yaml` to write the required full-index row IDs. Use `collect.merge.subset_rows` on the merged replay directory with those IDs to populate `activations/aime_v1/checkpoints`, retaining the original row numbers in `source_row`. Then run `python -m analyse.checkpoints run --config configs/aime_v1.yaml`. Exact original-data refitting requires the original traces and activation rows.

The code snapshot was assembled from research checkout `7b3031f`. Collected attempts recorded generation commit `fe34816`. The nested-box correction was `45cbc8d`. Late-analysis metadata records `bc2df82` and checkpoint metadata records `7f1a3ec`; both recorded dirty working trees. The released predictions are the record of the fitted analyses. Historical code comments referring to `claude.md` refer to working design notes summarized here.
