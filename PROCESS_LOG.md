# Model-1 feature-selection process log

Development doc (NOT submitted). Source material for the report's evaluation section.

Protocol: carve a fixed 500-sentence validation split from `train1.wtag` (seed 42),
train on the rest, select on the held-out split. `test1` is never touched during
selection. Each feature is judged on **the specific confusion it targets**, not
overall accuracy — a single split's overall accuracy (~11,850 tokens) has a noise
floor near the size of one feature's effect, so targeted confusion counts are the
deciding metric; overall accuracy is only checked for regressions/side-effects.

Baseline (current code, threshold 10): **8301 features, 96.0201% val acc** (11291/11759).

## Experiments

### C1 — position-aware capitalization (split `f_starts_with_capital` into initial/mid) — REJECTED
- Hypothesis: separate sentence-initial caps (noise) from mid-sentence caps (NNP signal).
- Result: 8312 features, 96.0286% (11292/11759) = **+1 token, +0.0085 pp**. Indistinguishable from noise.
- Cause: at position 1, `p_word == "*"` and `p_tag == "*"`, so f103 already learns
  `(*, *, c_tag)` and f104 learns `(*, c_tag)`. The tag-context features already encode
  sentence-initial position through the padding tags, making C1's split redundant.
  A principled hypothesis produced a null result because the information was already present.
- Action: reverted. Both rows kept in `experiments.csv` as evidence.
- **Carry-forward:** re-test C1 on **Model 2**. On 250 sentences, many `(*, *, tag)` trigrams
  are pruned by the threshold, so f103/f104 may not carry the sentence-initial signal there —
  the explicit feature could earn its place under small data even though it is redundant here.

Watched-cluster baseline (threshold 10): VBD->VBN 27, VBN->VBD 25, JJ->VBN 9, VBN->JJ 6 (total 67).

### C3 — auxiliary + -ed context (`f_aux_ed`, keyed on c_tag) — REJECTED
- Hypothesis: a preceding auxiliary ("has reached", "were resumed") disambiguates VBN from VBD,
  generalizing across auxiliaries where lexicalized f106 cannot.
- Result: 8303 features (**+2 only**), 96.0286% overall. Cluster 67 -> 66 (VBN->VBD 25->24);
  all other watched pairs unchanged. No regression, no benefit — within noise.
- Cause (two-part):
  1. **Redundant with f106.** f_aux_ed only fires when the previous word is an auxiliary, but
     f106 (prev_word, c_tag) already lexicalizes the common auxiliaries — (was, VBN), (had, VBN),
     (been, VBN) all survive threshold on 4500 sentences. C3 adds value only for rare auxiliaries
     (rare by definition -> few errors). Same structural failure as C1: signal already present.
  2. **Trigger misses the residual errors.** Gold-VBD errors (VBD->VBN, 27) are simple pasts not
     preceded by an aux, so f_aux_ed never fires on them. Hard VBN->VBD cases are aux-less
     participles (reduced relatives). The feature is blind to exactly the errors that remain, and
     a coarse (c_tag,)-only feature can only shift the global VBN prior, not disambiguate tokens.
- The `endswith(("ed","en"))` variant would not help: post-aux participles are already the easy cases.
- Action: reverted. Row kept in `experiments.csv` as evidence.
- **Takeaway for next features:** a feature redundant with an existing lexicalized feature (f106/f107)
  on the large corpus is dead weight here. Prefer features that (a) fire on the *hard* aux-less cases,
  or (b) condition on something the existing templates don't already encode. Also a strong Model-2
  candidate — on 250 sentences f106's aux lexicalization is mostly pruned, so f_aux_ed may carry real
  signal there.

## Cross-cutting finding (key report claim)

C1 and C3 failed for the **same structural reason: redundancy with an existing feature.** C1
duplicated f103/f104's padding-tag signal; C3 duplicated f106's lexicalized auxiliaries. In both
cases the error analysis correctly identified *which* confusions occur, but we wrongly assumed the
model *lacked the signal*. It didn't. This ties to Analysis 5: ~64% of errors fire 7+ features —
the model has the information and still errs. **The residual errors are discrimination failures
requiring non-local syntactic structure, not coverage gaps.** A local MEMM structurally cannot
represent "is this a main verb or a participle in a reduced relative clause"; that is a property of
the model class, not a missing feature. This reframes feature-hunting: only features adding
information **no existing template captures** can help.

C2 (internal hyphenation) is the decisive test of this claim: f101/f102 see prefixes/suffixes but a
hyphen *inside* "better-than-average" is neither, so C2 adds genuinely new information.
  * If C2 also nulls -> Model 1 is at its discrimination ceiling (redundancy wasn't the issue, the
    model class is); stop feature-hunting with airtight evidence.
  * If C2 moves NN<->JJ -> rule confirmed ("new info helps, redundant info doesn't") and we have a
    real feature. Cheap pre-accuracy tell: how many features C2 adds above threshold (C3 added +2;
    a healthy handful means multiple tags co-occur with hyphenated words = real signal).
After C2, stop on Model 1 (test1 measured 95.6450%, near ceiling) and pivot to Model 2 (25% of grade, at zero).

### C2 — internal hyphenation (`f_has_hyphen`, keyed on c_tag) — KEPT
- Hypothesis: a hyphen *inside* a token ("better-than-average", "long-term") signals JJ; this is
  information no existing template captures (f101/f102 see only prefix/suffix edges).
- Result: 8309 features (**+8**, a healthy handful = real signal), 96.0711% (11297/11759) =
  **+6 tokens overall**, ~6x the effect of C1/C3.
- Watched NN<->JJ cluster (baseline -> C2): JJ->NN 30->23 (-7, fixed), NN->JJ 27->33 (+6, new harm),
  VBN->JJ 6->4 (-2), JJ->VBN 9->10 (+1). Cluster net -2. Most of the +6 overall gain came from
  *outside* these pairs (hyphenated words rescued from CD/RB/NNP to correct JJ).
- Interpretation: confirms the rule "new info helps, redundant info doesn't" — C2 adds a signal no
  template had, and moved the needle where C1/C3 (redundant) did not. But the (c_tag,)-only keying is
  blunt: it pushes ALL hyphenated words toward JJ, fixing true adjectives while over-pulling true
  nouns (NN->JJ is now the single largest confusion). Net mildly positive; directional coherence
  (every shift points "toward JJ") + the +8 tell indicate real signal, not noise.
- Action: **kept.** Caveat for the report: the win is small (~0.05pp) and comes with a JJ
  over-prediction side effect; a context-conditioned variant could reduce the NN over-pull (future work).

## Model 1 conclusion
Three controlled experiments (select-on-validation, judge-on-targeted-confusion): two redundant
features (C1, C3) nulled out; one novel-information feature (C2) bought a small, coherent gain with a
side effect. Model 1 sits **near its discrimination ceiling** — residual errors are non-local
syntactic discrimination failures (main verb vs. participle in a reduced relative; noun vs. adjective
on ambiguous compounds) that a local MEMM structurally cannot resolve, not coverage gaps (64.1% of
test1 errors fire 7+ features: 661/1031). Final Model 1: baseline features + C2, **9045 features,
test1 = 95.6450% (22643/23674); known 96.4599%, unknown/OOV 86.8526%**. **Stop feature-hunting; pivot
to Model 2** (25% of grade, currently at zero). Carry-forward to Model 2: re-test C1 and C3 there —
on 250 sentences the existing templates (f103/f104 padding, f106 aux lexicalization) are largely
threshold-pruned, so features redundant on Model 1 may carry real signal under small data.

# Model 2 (small) — 250 sentences, <=500 feature cap

Strategy inverts vs Model 1: the binding constraint is no longer "what information is the model
missing" but "what can you afford to keep." No test2 file -> 5-fold CV over train2.wtag is the only
selection signal, and the CV mean (lightly adjusted for the 200->250 train-size effect) is also the
honest performance estimate for the 5% evaluation grade (graded on |estimate - actual|; do not inflate).
Tooling: `cv_model2.py` (K-fold CV, sweeps threshold x lambda x restrict-seen-tags, flags the cap).

**Pipeline de-risk (smoke test, thr=1 lam=1 restrict=True, 5-fold):** executed end-to-end clean.
CV acc 93.93%, but feat mean ~13k (massive breach) — unusable config, expected; it confirmed wiring
and cap detection.

**Threshold -> feature count on the FULL 250 (the binding constraint for the submitted model):**
thr 1=14904, 5=1765, 10=747, 15=488, 20=343, 25=270, 30=209, 40=161, 50=130. Valid (<500) starts at
thr=15 (488, no headroom); comfortable from thr=20. Note the doc's "664 features at default" was for
the f100-only skeleton; our enriched set (f101/f102 fire on rare words, and on 250 sentences nearly
every word is rare) explodes at low thresholds. **Model 2 needs a much higher threshold than Model 1.**
CV-fold (200-sentence) counts run lower than the 250 counts above, so CV won't catch a final-model
breach — the chosen config must be retrained on all 250 and verified <500 before committing.

**Step 3 — f100 prune: REFUTED (keep f100).** Hypothesis: restriction supplies known-word lexical
memory, so f100 is dead weight. At thr=15, f100 is only 47 features on the full 250 (488->441), so
dropping frees little. CV (restrict=True, lam=1): thr=15 drop-f100 = 91.80%, thr=14 = 91.86%,
thr=13 (498 feats, cap maxed) = 92.02% — all BELOW keeping f100 at thr=15 (92.86%). Dropping costs
~1pp even with the freed budget reinvested at a lower threshold. Mechanism: the 47 surviving f100
features are high-frequency words (the/of/to/that/punct); these are exactly the words restriction
CANNOT pin (they occur with multiple tags), so f100's lexical prior is what disambiguates them.
Restriction (free) handles low-freq unambiguous known words; f100 handles high-freq ambiguous ones —
**complementary, not redundant.** Third instance of the assignment's spine: error analysis says WHAT
fails, but guesses about WHICH feature fixes it are wrong until measured (C1/C3 predicted-helpful=null;
restriction predicted-harmful=+10pp; f100 predicted-droppable=costs 1pp).

**Best Model 2 config: thr=15, all features, restrict=True, lam=1.0 -> 92.86% CV, 488 feats on full
250.** The `drop_classes` machinery was an experiment scaffold; reverted from submitted preprocessing.py
for code-length after Model 2 was locked.

**C1/C3 on Model 2 — DECLINED as predictable null under scarcity (not untested).** Testing them here
would require contorting the *shared* preprocessing.py (add features, then have locked Model 1 exclude
them via drop_classes), spending submitted-code complexity against the 10% code-length grade to chase
a near-certain null. Prediction with reasoning: C1 stays redundant — 250 sentence-starts spread over
~12 plausible opening tags leaves 20-40 counts per (*,*,tag) trigram, comfortably above threshold 15,
so f103 retains the sentence-initial signal exactly as on Model 1. C3 has marginally more room (f106's
aux lexicalization is partially threshold-pruned at thr=15), but it was already noise on 10x the data,
and on 50-sentence CV folds its effect would sit below fold variance. Declined because expected
information gain does not justify the code-complexity cost — a deliberate trade, not an omission.

## Model 2 LOCKED
Config: train all 250 sentences, threshold 15, lambda 1.0, restrict-seen-tags ON at decode.
- weights_2.pkl: **488 features** (<500 cap, 12 headroom). main.py default threshold is model-conditional
  (10 for model 1, 15 for model 2); explicit --threshold overrides for the grader.
- comp_m2_318280294.wtag: validated, 1000 sentences, 0 format problems.
- Restriction verified empirically (not just by code trace): 0 seen-tag violations across 19,821
  known-word tokens in the submitted file; a contrast decode with restriction OFF gave 117 violations
  on 40 sentences (35/40 sentences changed). comp_m2 was definitively tagged restriction ON.
- **Honest performance estimate for the 5% grade: ~92.9% +/- ~1pp (fold variance), nudged slightly
  upward for the full 250-sentence training set -> report as "roughly 93%."** Basis: the five CV folds
  were [0.919, 0.935, 0.916, 0.942, 0.930] -> mean 92.84%, fold std ~1.0pp; 95% CI on the mean ~±0.95pp
  (normal) / ±1.35pp (t, df=4). **Lead with the band, not a point.** A sharp "93.2%" claims more
  precision than 5 folds support: fold-to-fold variance (~1pp) is the dominant uncertainty and dwarfs
  the +~0.35pp train-size adjustment (folds train on 200 sentences; the submitted model trains on all
  250 — the threshold learning curve implies a sub-1pp gain from 200->250). So the honest report is a
  ~92.9% center with a ~1pp band, adjusted slightly up for the extra 20% of data. Calibration
  (|estimate - actual|) is what is graded, so the band — not a falsely precise point — is the report.

## Reproducibility (reproduction interface = hard zero on mismatch)
Verified the documented reproduction path regenerates identical competition files.
- **Inference path (grader's path):** generate_comp_tagged.py on the committed weights reproduces
  comp_m2 BYTE-IDENTICAL.
- **Found a nondeterminism gap:** optimization.py init `w_0 = np.random.normal(...)` was unseeded, so a
  full main.py retrain could converge differently. Also `calc_represent_input_with_features` iterated
  the tag SET (`enumerate(tags)`), whose order varies under hash randomization, perturbing FP summation
  in the objective by ~1e-9. Together: retrains gave comp-identical output but weights differing by ~1e-9.
- **Fixes (2 lines):** `np.random.seed(42)` before w_0 (optimization.py); `tags = sorted(...)` in
  calc_represent_input_with_features (preprocessing.py). Now training is bit-deterministic.
- **Confirmed:** two independent Model 2 retrains -> weights EXACTLY identical (np.array_equal) and
  comp_m2 byte-identical. Model 1 retrained on the seed+sorted path -> 9045 features, test1 = 95.6450%
  (unchanged to the token; convex objective, same optimum). Both committed weights are now on the
  deterministic path; comp_m1 re-validated (1000 sentences, OK).

**Sweep results** (thresholds {15,20,25,30,40} x lambdas {0.5,1,2} x restrict {True,False}, 5-fold):

- **restrict-seen-tags: prediction REFUTED.** We predicted restriction would *hurt* on small data
  (a word seen once gets pinned to one tag). It *helps massively*: restrict=True ~90.6-92.9% vs
  restrict=False ~72.7-82.7% — a **~10pp gap at every threshold**. Mechanism: with 250 sentences and
  a high threshold, the feature model is too thin to discriminate, so it defaults known words to
  globally-common tags (NN). A word's single observed tag is almost always correct (most types are
  unambiguous), so pinning known words to seen tags is a far stronger signal than the under-trained
  feature model. Crucially, `word_to_seen_tags` is **lexical memory that lives OUTSIDE the 500-feature
  budget** — restriction reintroduces, for free, the lexical knowledge the high threshold stripped from
  f100. Strategic upshot: offload lexical memory to restriction (free), spend the 500 features on
  generalization. restrict=True is mandatory for Model 2.
- **Threshold: lower = better** (more features survive), monotonic. thr=15 ~92.8% > thr=20 ~91.6% >
  thr=25/30 ~91.5% > thr=40 ~90.6%. Best: **thr=15, lam=1.0, restrict=True = 92.86% CV**
  (folds [0.919,0.935,0.916,0.942,0.930]).
- **Lambda: negligible** (<0.1pp within each threshold); lam=1.0 fine.
- **Cap tension:** thr=15 CV max_feat=407, but on the FULL 250 it is 488 — valid but only 12 below the
  cap, leaving NO room to add features in Step 3. thr=20 (full-250 count 343) leaves 157 headroom for
  feature experiments. Decision deferred until after Step 3 feature work (pruning f100 may free budget
  and shift the optimal threshold).

## Decoding exactness (A1 — beam losslessness)
Prior checks only ever compared beam-200 restricted vs beam-200 unrestricted — never beam-200 vs a
true exact (no-beam) search, so the implicit "exact decode" framing was unverified. Ran an exact decode
(BEAM_SIZE overridden to 1e9 in memory only; committed inference.py untouched) on the first 150 test1
sentences (3,627 real tokens), restrict_seen_tags=True to match the setting that produced comp_m1, and
compared tag-for-tag to the committed beam-200 decode.
- **Result: IDENTICAL on all 150 sentences / 3,627 tokens** — zero differing tags. The exact pass took
  47.0s vs 19.0s for beam-200, i.e. the beam was genuinely pruning states (~2.5x the work without it)
  yet never pruned the winning path on this sample.
- Mechanism: with restrict_seen_tags ON, the per-word candidate set is small, so the live state set
  rarely approaches 200 and the surviving high-probability paths are retained.
- **Report wording (chosen):** "beam 200 verified lossless against exact search on a sample of 150
  test1 sentences (3,627 tokens); no tag differences." Hedge to "on the sampled sentences" — not a
  global proof, but strong empirical support for treating the decode as exact.

## Code-length pass + reproduction re-verify (E2/E3)
- **E2 (safe cleanup only):** removed two redundant debug prints from `preprocess_train` in
  preprocessing.py (the duplicate `print(n_total_features)` — already printed inside `get_features_idx`
  as "you have N features!" — and the per-feature-class count loop). Stdout-only; cannot affect
  `weights_*.pkl` or the comp files, so reproduction is unaffected by construction.
- **E1 (inference re-sort) DEFERRED.** The only output-safe rewrite is order-*preserving* (filter the
  already-sorted `possible_tags` instead of re-sorting the per-word candidate set), which saves 0
  non-blank lines; its only benefit is a small, ungraded decode speedup against the most
  reproduction-critical file, with no VM (G3 blocked) to confirm on. Not worth touching inference.py
  before the VM re-verify. Revisit alongside G3.
- **E3 (reproduction re-verify, local):** regenerated BOTH comp files from the committed weights via
  generate_comp_tagged (temp sid, committed files untouched) and compared by sha256:
  - comp_m2: `671255af...27fdf` == committed -> IDENTICAL.
  - comp_m1: `c05e391d...0727f0` == committed -> IDENTICAL.
  Confirms the grader's inference path reproduces both committed comp files byte-for-byte locally, and
  that the preprocessing.py edit is reproduction-neutral. VM-side confirmation (G3) still pending.

## Packaging self-check (G1/G2) + the sentence-575 false positive
- Built HW1_318280294.zip (73.5 MB; 337 MB weights_1.pkl deflates well) with exactly 5 top-level items
  (code/, trained_models/, comp_m1/2, report.pdf). code/ holds only the 5 required .py (error_analysis.py
  excluded as a dev tool); no __pycache__.
- submission_check: Model 1 = 9045 features (<10000), Model 2 = 488 (<500); comp_m2 OK (1000 sentences).
- **comp_m1 flagged "1 sentence format issue" (sentence 575) — confirmed FALSE POSITIVE.** Decision:
  submit comp_m1 as-is. Evidence: comp1.words[575] ends in the token `days.` (the period is glued onto
  the word IN THE INPUT data — a tokenization quirk), so that input line has 22 tokens. Our comp_m1[575]
  has 22 tokens, last = `days._.` (word `days.`, tag `.`), matching the input word-for-word. The error
  comes from submission_check lines 99-100, a lenient un-gluing heuristic: any line ending `...X._.`
  (no space before `._.`) gets a space inserted to rescue files that glued a sentence-final period.
  Here the input word legitimately ends in `.`, so the heuristic splits `days._.` -> `days ._.`,
  inventing a 23rd token. Raw alignment is 22==22 and a grader aligning to the 22 input tokens scores it
  correctly. No local fix is both correct and check-passing (splitting mismatches the input word;
  changing the predicted tag would game the model), so the file is left as-is. Only sentence 575 (the
  sole period-glued final token in comp1) trips it; comp_m2 is unaffected.
