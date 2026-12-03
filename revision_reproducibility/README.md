# Arabic ABSA: Reproducibility Package

## Study

Zero-Shot and Few-Shot Prompting for Arabic Aspect-Based
Sentiment Analysis: Effects of Demonstration Selection
and Aspect-Category Frequency.

This package supports reconstruction of the original
experiments and additional revision analyses.

## Dataset and access

Dataset reference:

https://doi.org/10.21227/5kq4-mm49

The experimental identifier files have been verified
against the local AraMABSA source dataset.

Correspondence with the published IEEE DataPort dataset has been verified.

The experimental candidate and evaluation annotations
may include study-specific annotation adjustments
or adjudication. They must not automatically be
assumed identical to every publicly distributed
dataset version.

This package does not include original review texts,
individual human annotations, model prediction
matrices, or complete data-bearing prompts.

Authorized access to the corresponding experimental
data and predictions is required for exact
reconstruction of all results.

## Experimental partitions

- Initial candidate pool: 200 reviews.
- Final screened candidate pool: 195 reviews.
- Held-out evaluation set: 400 reviews.
- Transformer training set: 845 reviews.
- Transformer development set: 210 reviews.

## Identifier files

| File | Content | Records |
|---|---|---:|
| cand.csv | Candidate identifiers and screening status | 200 |
| eval.csv | Evaluation identifiers | 400 |
| orig.csv | Original ordered demonstrations | 35 |
| sens.csv | Sensitivity ordered demonstrations | 85 |
| pools.csv | Sensitivity candidate subsets | 468 |
| retrieval.csv | Query-dependent selections | 2000 |
| xlmr.csv | Transformer partition identifiers | 1055 |
| flags.csv | Recorded retrieval overlap exclusions | 3 |

Demonstration order must be preserved.

## Label mapping

0 = Absent
1 = Negative
2 = Neutral
3 = Positive

Aspect order:

1. Service
2. Food
3. Room
4. Facilities
5. Public areas
6. Location

The corresponding Arabic names are defined in the
evaluation and prompt modules.

## Code files

- preprocess.py: Original Arabic preprocessing.
- selection.py: Random, keyword and semantic selection.
- additional_selection.py: Sensitivity and retrieval.
- prompt.py: Executable prompt reconstruction.
- prompt_config.json: Arabic instructions and settings.
- evaluation.py: Evaluation metrics.
- bootstrap.py: Paired statistical analysis.
- analysis_plan.json: All 180 comparison definitions.
- run_analysis.py: Executable analysis driver.

## Selection methods

Random selection uses NumPy default_rng with sampling
without replacement and seeds 11, 22, 33, 44 and 55.

Keyword selection uses the original Arabic aspect
and sentiment phrase/stem inventories contained in
selection.py.

The greedy objective prioritizes IDF-weighted new
category coverage, new category count, weighted new
cue coverage per word, total weighted new cue
coverage, and new cue count.

Tie-breaking uses shorter word count, shorter
character count, and ascending candidate identifier.

IDF weights are computed separately for category
and cue features using eligible candidates.

Semantic selection uses:

- intfloat/multilingual-e5-small
- Model revision:
  614241f622f53c4eeff9890bdc4f31cfecc418b3
- Input prefix: query:
- Embedding dimension: 384
- L2-normalized embeddings
- Embedding batch size: 16
- K-means clusters: 5
- Original clustering seed: 20260805
- K-means initializations: 50
- One representative per cluster
- Final order: ascending candidate identifier

Query-dependent retrieval ranks eligible candidates
by descending cosine similarity, with ascending
candidate identifier as the tie-breaker.

The three original recorded overlap exclusions
are provided in flags.csv.

## Sensitivity analyses

Three matched candidate subsets of 156 reviews
use seeds 101, 202 and 303.

Semantic initialization sensitivity uses
seeds 20260806 and 20260807.

Order sensitivity includes reversed order
and permutation [3, 1, 5, 2, 4], using
one-based demonstration positions.

One semantic configuration reproduced the original
ordered set and reused its predictions.

## Prompt and inference configuration

The exact Arabic instructions and JSON schema
are contained in prompt_config.json.

- Model: gpt-5.4-mini-2026-03-17
- Temperature: 0.0
- Reasoning effort: none
- Maximum output tokens: 150
- Endpoint: /v1/responses
- Strict structured JSON output

Inference dates (UTC):

- Original five-shot: 9 August 2026.
- Original zero-shot: 12 August 2026.
- Sensitivity: 29 November 2026.
- Query-dependent: 30 November 2026.

All 10,000 experimental LLM request bodies were
reconstructed and matched as collections against
the saved request bodies, including multiplicities.

The recorded responses were successfully completed
with no recorded refusals, truncation, request
failures, or inference retries.

Recorded output lengths ranged from 46 to 52 tokens.
No response reached the 150-token limit.

These observations describe recorded experimental
requests and do not establish the absence of
unobservable provider-internal retries.

## Evaluation and statistical analysis

ACD macro-F1 averages six category-level F1 scores.

ACSC macro-F1 uses fixed sentiment labels 1, 2 and 3
over the specified pooled evaluation scope.

Missed gold aspects are retained as errors under
ACSC gold evaluation.

The correctly detected scope includes only aspects
present in both gold and predicted annotations.

Zero-division scores are set to zero.

Joint metrics require both the aspect and sentiment
to be correct.

EMR requires the complete six-aspect vector to match.

Random-family statistics average five individual
configuration scores. Transformer-family statistics
average three seed-specific scores.

Sample standard deviation uses ddof=1.

The paired review-level bootstrap uses 10,000
replicates, each sampling 400 reviews with replacement.

All conditions in a comparison use identical sampled
review indices. All six aspect labels are retained
for each sampled review.

Unsupported sentiment classes remain in the fixed
macro-F1 label inventory. No replicate is discarded.

Bootstrap uncertainty is conditional on the selected
demonstrations and trained models. It does not
estimate variability over all possible demonstration
sets or training runs.

The seven comparison families retain their own
Bonferroni corrections.

## Installation

Install the core dependencies:

    pip install -r requirements.txt

Embedding generation additionally requires compatible
PyTorch and sentence-transformers installations and
access to the pinned embedding model.

## Selection example

With an authorized candidate DataFrame containing
candidate_id and the required preprocessing views:

    from selection import select_random, select_keyword

    random_ids = select_random(pool, seed=11)
    keyword_ids, diagnostics = select_keyword(pool)

Semantic selection requires embeddings aligned with
ascending candidate identifier order.

## Prompt reconstruction example

    from prompt import build_prompt, load_configuration
    from prompt import build_request

    configuration = load_configuration()

    request = build_request(
        custom_id,
        ordered_demonstrations,
        target_review_text,
        configuration
    )

The demonstration records must contain candidate_id,
prompt_text and the six Arabic aspect-label columns.

Do not place evaluation gold annotations in the
target-review prompt.

## Running the complete evaluation

Prepare an authorized NPZ input containing:

- validation_ids: the 400 evaluation identifiers
  in ascending order, corresponding to eval.csv.
- gold: the aligned 400 x 6 gold annotation matrix.
- One aligned 400 x 6 prediction matrix under each
  configuration name required by analysis_plan.json.

All labels must be integers in {0, 1, 2, 3}.

Then run:

    python run_analysis.py authorized_data.npz results

The driver creates a new output directory and
produces overall metrics, per-aspect metrics,
paired contrasts and comparison-family summaries.

The supplied data must include the independent human
annotations and all three transformer prediction sets
to reproduce the complete comparison plan.

## Verification scope and limitations

The original preprocessing and seven original
demonstration sets were reproduced exactly.

All 17 sensitivity configurations and all 400
query-dependent rankings were reproduced.

Semantic and retrieval verification used saved
embeddings. Embeddings were not independently
regenerated during release verification.

Retrieval reconstruction used recorded overlap
exclusions rather than rerunning text-overlap screening.

The 30 evaluation configurations and 420 overall
metric values were independently recalculated.

Historical statistical verification reproduced
178 full-precision contrasts and the adjusted
confidence intervals for two additional zero-shot
frequency contrasts at the reported precision.

All 180 reconstructed comparison outcomes were
subsequently verified using the executable driver.

The package provides selection and evaluation code.
It does not constitute a complete transformer-training
pipeline or redistribute trained model checkpoints.

Exact reproduction requires the corresponding
experimental annotations and prediction matrices.


## Published dataset correspondence

All 1,721 local AraMABSA review identifiers were
matched to the published IEEE DataPort dataset.

The following experimental partitions were verified:

- Initial candidate pool: 200/200 identifiers.
- Held-out evaluation set: 400/400 identifiers.
- Transformer partitions: 1,055/1,055 identifiers.

The three experimental partitions were verified
to be disjoint by review identifier.

## Annotation correspondence

The study-specific annotations are not completely
identical to the published annotations.

The comparison identified:

- Candidate pool: 37 differences among 1,200
  aspect labels, involving 27 reviews.
- Evaluation set: 25 differences among 2,400
  aspect labels, involving 21 reviews.

All reported experimental results use the original
study-specific annotations.

Published annotations should not be substituted
for the study-specific annotations when attempting
exact reproduction.

## Release scope

Original review texts, individual human annotations,
individual model predictions and complete data-bearing
prompts are not included.

Exact numerical reproduction requires authorized
access to the corresponding experimental annotations
and predictions.

Original dataset-source mappings are withheld because
their redistribution permission has not been confirmed.

Experiment-specific partition and demonstration
identifiers are included.
