# xList-Hate-TF

**Train-free hate speech detection with an explicit, editable decision rule.**

An LLM answers ten fixed yes/no questions about a text ("does it target a
protected group?", "is there hostility?", "does the speaker endorse the content
or merely quote it?"). A short Boolean rule then turns those ten answers into a
decision. Nothing is learned from dataset labels at the decision stage, so the
criterion can be read, audited, and changed without retraining anything.

```
Common-Core        q1 & q2 & q9 & (q3 | q4 | q5 | q6 | q7 | q8)
Legal-Narrow       q1 & q9 & (q7 | q8)
Platform-Broad     q1 & q9 & (q2 & ((q3 | ... | q8) | q10))
Severity-Override  q1 & q9 & ((q7 | q8) | (q2 & (q3 | ... | q6)))
```

---

## Quick start

```bash
git clone <repo-url> && cd xlist-hate-tf
uv sync                                     # https://docs.astral.sh/uv/
uv run scripts/misc/download_data.py        # the five benchmarks, ~5 min
```

That is the whole setup. Everything else writes into `runs/`, which is created
on first use.

**If you only want to check the analysis and the tables**, you need the
generated artifacts (checklist answers and baseline predictions). Regenerating
them needs a GPU and about a week; see [Full pipeline](#full-pipeline). Given
the artifacts, reproducing every reported number takes minutes on a laptop:

```bash
uv run scripts/checklist/bootstrap_analysis.py    # confidence intervals, significance tests
uv run scripts/misc/r2_latex_tables.py            # the LaTeX tables
```

**If you want to try the method on your own text**, the two steps are
`scripts/checklist/generate_checklist.py` (ask the ten questions) and
`scripts/checklist/train_free_checklist_eval.py` (apply the rules). The rules
themselves are plain Boolean functions at the top of the second file, and are
the place to start reading.

---

## What the experiments cover

|  |  |
|---|---|
| **Benchmarks** | Measuring Hate Speech, HateXplain, Stormfront, ETHOS, HateCheck |
| **Answering models** | small: `llama3-1b`, `llama3-3b`, `gemma3-4b` · mid: `mistral-7b`, `llama3-8b`, `gemma3-12b` · big: `mistral-24b`, `gemma3-27b` |
| **Baselines** | prompting (zero-shot, few-shot, few-shot CoT, policy-in-prose), a supervised QLoRA classifier, and a learned decision-tree aggregator |
| **Seeds** | trained baselines are fitted under 42, 43 and 44 |

Every reported figure for a trained baseline is **out of domain**: its average
runs over the source datasets other than the one being scored, and ETHOS and
HateCheck have no training split at all. This matters when comparing against
numbers in the literature, which are usually in-domain.

---

## Repository layout

```
prompts/              the exact prompts used, version-controlled
  checklist/            one file per question: wording, rationale, exemplars
  checklist_prompt.yml  the system prompt wrapping them
  baselines/            the prompting-baseline prompts
src/                  library code (path layout, bootstrap, scoring)
scripts/              one step of the pipeline per file
experiments/          drivers that schedule the GPU jobs
runs/                 everything generated (git-ignored, created on first use)
  data/                 downloaded benchmarks
  artifacts/            checklist answers
  results/              adapters and per-example predictions
  analysis/             the analysis CSVs
  rule_metrics/         rule scores by model-size group
  figures/
```

Paths are defined once, in `src/utils/paths.py`. Import them from there rather
than hardcoding. Set `XLIST_RUNS` to move `runs/` elsewhere (see `example.env`).

---

## Full pipeline

The stages are ordered; each consumes what the previous one wrote. Stage 2 needs
GPUs, the rest do not.

### 1. Data

```bash
uv run scripts/misc/download_data.py         # the five benchmarks
uv run scripts/misc/build_mhc_samples.py     # Multilingual HateCheck (cross-lingual only)
```

Each corpus is reduced to `example_id`, `text` and a binary `label`, so nothing
downstream needs to know which benchmark it is reading.

### 2. Generation and training (GPU)

```bash
python experiments/generation/checklist_generation_experiments.py --use_ray
python experiments/direct/direct_generation_experiments.py --use_ray
python experiments/supervised/supervised_train_experiments.py --use_ray
python experiments/supervised/supervised_test_experiments.py --use_ray
```

Two drivers print shell commands on stdout instead of scheduling them, for use
with any other scheduler:

```bash
uv run experiments/direct/prompting_ablation_commands.py > jobs.txt
uv run experiments/crosslingual/crosslingual_commands.py --skip_existing > jobs.txt
```

> **Two interpreters, on purpose.** The drivers in `experiments/` only schedule
> work and run under a conda environment built from `ray-env.yml`. Each job they
> schedule shells out to `uv run scripts/...`, which resolves this repository's
> own `.venv` (torch, vLLM, transformers) regardless of what launched it. Set
> `UV_PATH` so the drivers can find `uv`, and always launch from the repository
> root. If you are not using Ray, ignore all of this and run the scripts in
> `scripts/` directly.

Hardware: a 24GB GPU. Checkpoints above 7B are served with 4-bit AWQ
quantization and fine-tuned with QLoRA to fit.

### 3. Aggregation

```bash
uv run scripts/misc/create_summary.py                       # consolidate baseline metrics
uv run scripts/checklist/train_free_checklist_eval.py       # apply the four rules
uv run scripts/checklist/train_checklist_decision_tree.py   # learned-aggregator baseline
```

### 4. Analysis

Independent of each other, runnable in any order, all writing CSVs into
`runs/analysis/`.

```bash
uv run scripts/checklist/bootstrap_analysis.py          # CIs, paired tests, McNemar, error rates
uv run scripts/direct/prompting_ablation_analysis.py    # does the checklist beat the same policy in prose?
uv run scripts/supervised/source_target_matrix.py       # in-domain vs out-of-domain transfer
uv run scripts/misc/seed_variance.py                    # how much the training seed moves the baselines
uv run scripts/checklist/feature_selection.py           # which questions carry the signal
uv run scripts/checklist/question_agreement.py          # do models agree on the answers?
uv run scripts/checklist/state_space_coverage.py        # which answer patterns actually occur
uv run scripts/checklist/dataset_divergence.py          # how the benchmarks differ
uv run scripts/checklist/lodo_analysis.py               # picking a rule without seeing the target
uv run scripts/misc/crosslingual_analysis.py            # transfer to ten further languages
uv run scripts/misc/inference_cost.py                   # what ten questions cost
```

### 5. Tables and figures

```bash
uv run scripts/misc/r2_latex_tables.py          # most of the LaTeX tables
uv run scripts/misc/train_free_assets.py        # rule ablation table, trade-off figure
uv run scripts/misc/confusion_figure.py         # confusion matrices
uv run scripts/misc/checklist_supplementary.py  # the full prompts, as supplementary material
```

---

## Where each result comes from

| Result | Computed by | Rendered by |
|---|---|---|
| Main F1 table | `checklist/bootstrap_analysis.py` | `misc/r2_latex_tables.py` |
| Paired differences, all paired tests | `checklist/bootstrap_analysis.py` | `misc/r2_latex_tables.py` |
| Prompting ladder | `direct/prompting_ablation_analysis.py` | `misc/r2_latex_tables.py` |
| Error rates, recall and precision | `checklist/bootstrap_analysis.py` | `misc/r2_latex_tables.py` |
| Confusion matrices | `misc/confusion_figure.py` | itself |
| Rule ablation, performance/prevalence trade-off | `checklist/train_free_checklist_eval.py` | `misc/train_free_assets.py` |
| Question informativeness figures | `checklist/feature_selection.py` | itself |
| Question agreement and redundancy | `checklist/question_agreement.py` | `misc/r2_latex_tables.py` |
| Supervised source-to-target matrix | `supervised/source_target_matrix.py` | `misc/r2_latex_tables.py` |
| Seed variance | `misc/seed_variance.py` | `misc/r2_latex_tables.py` |
| State-space occupancy | `checklist/state_space_coverage.py` | `misc/r2_latex_tables.py` |
| Dataset divergence | `checklist/dataset_divergence.py` | `misc/r2_latex_tables.py` |
| Cross-lingual transfer | `misc/crosslingual_analysis.py` | `misc/r2_latex_tables.py` |
| Rule selection under LODO | `checklist/lodo_analysis.py` | `misc/r2_latex_tables.py` |
| Inference cost | `misc/inference_cost.py` | `misc/r2_latex_tables.py` |
| Question provenance | `misc/question_provenance.py` | itself |

Every script takes `--help`, and each one's docstring explains what it measures
and why it measures it that way. `question_provenance.py` additionally needs a
path to the manuscript's definition table, via `--definitions`.

---

## Reproducibility

**Decoding is stochastic.** Generation runs at temperature 1.0, so regenerating
the checklist answers will not reproduce them exactly. The serving settings of
every run are recorded in the `args.yaml` written beside it, and the
cross-lingual driver reads them back so each model is loaded as it was.

**The rules are deterministic.** Given the answers, the four rules have no seed
and no fitted parameter. What moves their score is the answers they are given
and the sample of the test set they are scored on, which is why the confidence
intervals come from resampling the test set rather than from re-running
anything.

**Comparisons are paired.** Within a benchmark, every approach is evaluated on
the same bootstrap resamples, so the variance the approaches share cancels.
Reported p-values are Holm-corrected within each family of comparisons.

**Unanswered predictions count as negative.** A prompting baseline sometimes
fails to emit a verdict. Those rows are mapped to the negative class rather than
dropped, so every method is scored on exactly the same examples. A response with
no well-formed answer tag whose entire text is "Yes" or "No" is recovered as
that verdict. The rule lives in one place, `src/direct_prompting/scoring.py`,
and is shared by everything that scores predictions.

**Runs are checked for alignment.** Before comparing runs of the same (model,
benchmark), `bootstrap_analysis.py` verifies they carry the same label vector as
the benchmark's reference, and skips with a printed notice any run whose labels
or example set disagree. Each model-size group is then restricted to the models
present for every approach, so averages within a group always summarise the same
models. Those notices are worth reading: they mean an artifact was generated
against a different draw of the data and should be regenerated.
