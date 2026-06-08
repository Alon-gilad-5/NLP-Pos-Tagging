# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Technion NLP HW1: a **MEMM (Maximum-Entropy Markov Model) part-of-speech tagger**, trained with L-BFGS and decoded with a second-order (trigram-state) Viterbi. Two models are trained from the same code on different data:

- **Model 1 (large)** — trained on `data/train1.wtag` (5000 sentences), evaluated on `data/test1.wtag`, tags `data/comp1.words`. **Hard cap: ≤ 10,000 features** (exceeding → grade 0).
- **Model 2 (small)** — trained on `data/train2.wtag` (250 sentences), tags `data/comp2.words`. **Hard cap: ≤ 500 features** (exceeding → grade 0).

Feature count is controlled almost entirely by `--threshold` (minimum occurrences for a feature to be kept). The defaults overflow Model 2's cap; `--threshold 10` brings Model 1 to ~1561 and Model 2 to ~75 features. Always check the count against the cap after any feature change.

## Commands

All commands run **from the repository root** (not from `code/`). Scripts use CWD-relative paths like `data/...` and `trained_models/...`; running `python code/main.py` from root puts `code/` on `sys.path` so the intra-package imports resolve.

```bash
# Train a model (writes trained_models/weights_<n>.pkl AND the tagged competition file comp_m<n>_<sid>.wtag)
python code/main.py --sid 123456789 --model 1 --threshold 10
python code/main.py --sid 123456789 --model 2 --threshold 10

# Re-tag competition files from already-trained weights (inference only, no retrain)
python code/generate_comp_tagged.py --sid 123456789 --model 1

# Error analysis on a tagged test set (known/unknown accuracy, confusion pairs)
python code/error_analysis.py --model 1

# Full Model-1 diagnostic suite (root-level dev tool, NOT submitted)
python diagnose_model1.py

# Validate the final submission zip before handing in
python submission_check.py --sid 123456789
```

`main.py` flags: `--model`/`--model_number` (1|2), `--threshold` (default 1), `--lam` (L2 regularization, default 1).

`init.sh` calls `uv sync`, but there is **no `pyproject.toml`** in the repo — `uv sync` will fail as-is. In practice install the allowed packages directly (`scipy numpy pandas matplotlib tqdm`) or add a pyproject before relying on uv. Only Standard Python + scipy/numpy/pandas/matplotlib/tqdm are permitted; ready-made Viterbi/MEMM/n-gram libraries are forbidden.

## Pipeline architecture

The training/inference flow spans four files in `code/` and is easiest to understand as one pipeline:

1. **`preprocessing.py`** — the data + feature layer.
   - `FeatureStatistics.get_word_tag_pair_count` reads a `.wtag` file, pads each sentence with two `("*","*")` start tokens and one `("~","~")` stop token, builds the **history list**, and counts every feature occurrence.
   - A `History` is the 7-tuple `(c_word, c_tag, p_word, p_tag, pp_word, pp_tag, n_word)` — current/prev/prev-prev word+tag plus the next word. This tuple shape is the contract used everywhere (inference builds the same tuples).
   - `Feature2id.get_features_idx` assigns a contiguous integer id to each feature seen `>= threshold` times. **This is where the parameter count is decided** — `n_total_features` must stay under the model's cap.
   - `Feature2id.calc_represent_input_with_features` builds two sparse boolean matrices consumed by the optimizer: `small_matrix` (one row per true-tag history) and `big_matrix` (one row per history × every possible tag, used for the partition function).
   - `represent_input_with_features(history, feature_to_idx)` returns the active feature-index list for a single history. **It must stay perfectly in sync with `_count_features`** — both encode the same feature definitions (f100–f107 + the extra features below). Inference and training both call it.

2. **`optimization.py`** — `calc_objective_per_iter` computes the regularized max-entropy negative log-likelihood and its gradient (empirical counts − expected counts − λw) in vectorized form over the sparse matrices. `get_optimal_vector` runs `scipy.optimize.fmin_l_bfgs_b` and pickles `(optimal_params, feature2id)` to `weights_<n>.pkl`.

3. **`inference.py`** — `memm_viterbi` is a second-order Viterbi where each DP state is the tag pair `(y_{k-2}, y_{k-1})`. Key subtleties:
   - `restrict_seen_tags` prunes *outgoing* candidate tags for known words to tags seen with them in training (via `feature_statistics.word_to_seen_tags`), but the softmax denominator `q(tag | history)` is **always** normalized over the full real tagset — restriction must not change the probability, only which transitions are explored.
   - Padding/stop tags `*` and `~` are never emitted. `BEAM_SIZE = 200` prunes the state set each step.
   - `tag_all_test` writes predictions in `word_TAG` format. `tagged=True` for `.wtag` inputs, `tagged=False` for `.words` competition inputs.

4. **`main.py`** — orchestrates preprocess → train → reload → tag-competition-file for one model.

### Feature set
f100–f107 follow Ratnaparkhi (1996): f100 word/tag; f101/f102 suffixes/prefixes (length ≤ `MAX_AFFIX_LEN`=4, **rare words only**, `words_count <= RARE_WORD_MAX_COUNT`=5); f103/f104/f105 tag trigram/bigram/unigram; f106/f107 previous/next word with current tag. Four extra orthographic features cover the assignment's number/capitalization requirement: `f_contains_digit`, `f_all_digits`, `f_starts_with_capital`, `f_all_caps`. To add a feature you must touch **three** places in lockstep: `FEATURE_NAMES`, `_count_features`, and `represent_input_with_features`.

## Important gotchas

- **`code/` is the canonical submission source.** The repo root contains older duplicate copies of `inference.py`, `preprocessing.py`, `optimization.py`, `main.py`, and `generate_comp_tagged.py` (dated a day earlier). Edit the versions under `code/`; `submission_check.py` only validates `code/` inside the zip. The root duplicates and `diagnose_model1.py` are dev-only and not submitted.
- **Pickle size:** `weights_<n>.pkl` stores the *entire* `feature2id` object, including the large sparse training matrices and history list, so `weights_1.pkl` is hundreds of MB. Inference (`generate_comp_tagged.py`, `error_analysis.py`) only needs `optimal_params[0]` (the weight vector) and the feature index maps.
- **Submission format is strict** (mismatch → grade 0). The zip must be `HW1_<sid>.zip` containing exactly: `code/` (with all five required `.py` files), `trained_models/` (`weights_1.pkl`, `weights_2.pkl`), `comp_m1_<sid>.wtag`, `comp_m2_<sid>.wtag`, `report_<sid>.pdf`. Run `submission_check.py --sid <sid>` from a directory containing both the zip and `data/`.
