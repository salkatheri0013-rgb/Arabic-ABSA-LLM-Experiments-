# Arabic ABSA zero-shot and fixed five-shot experiments — code only

This repository contains the **code-only research notebook** for zero-shot and globally fixed five-shot Arabic aspect-based sentiment analysis (ABSA). Strategies include five random demonstration sets, one keyword-based set, and one semantic-based set. This is a **historical research notebook**, not a tested one-command reproducibility pipeline: some later cells resume prior jobs, and several cells are diagnostic/recovery steps.

## Dataset origin and evaluation design

The experiments use **AraMABSA**, a dataset of **1,721 annotated Arabic hotel reviews** introduced in the researchers' **previously published work**. **This experiment did not create a new hotel-review dataset.** The original dataset and its annotations are distinct from this public **code-only** release. Cite the prior AraMABSA publication in any work that uses the dataset.

### Original AraMABSA publication

Alkatheri, S.; Alahmadi, D.; Almatrafi, O. Arabic Multimodal Dataset for Aspect-Based Sentiment Analysis. *Applied Sciences* **2026**, *16*(20), 9999. https://doi.org/10.3390/app16209999

The dataset was used in the present study as follows:

- **400 held-out reviews:** a gold-standard evaluation subset; its reference annotations were independently assessed by two annotators and disagreements were resolved through adjudication. The **review texts**, but **not their gold labels**, were supplied as held-out model inputs.
- **Separate independent human annotation:** an additional human annotator classified the **same 400 held-out reviews**, producing a distinct set of predictions for comparison **against the held-out gold standard**. This human benchmark **was not used to construct the gold labels or prompt demonstrations**.
- **Remaining 1,321 reviews:** the source for demonstration-candidate construction. A two-stage selection initially yielded **200 candidates**, followed by a duplicate/overlap audit, leaving **195** in the final demonstration-selection pool. The 400 held-out reviews were excluded from this pool.
- Each fixed five-shot demonstration set was reused across the same 400 review texts; no held-out gold labels or independent human labels were included in model prompts.

See [DATA_PROVENANCE.md](DATA_PROVENANCE.md) for the distinction between the previously published dataset, the held-out reference labels, and the separate human evaluation. **Neither the 400 held-out review texts nor either annotation set is distributed here.**

## Data availability and privacy

**No Booking.com reviews, AraMABSA review records, held-out gold-standard annotations, independent human annotations, demonstration examples selected from the dataset, raw prompts containing original reviews, or review-level model predictions are included in this repository.** Dataset and review redistributions are restricted; obtain access through the rights holder or your authorized source. Do not upload original review text or completed notebook outputs.

The notebook has had all saved execution outputs and local Windows file paths removed. Hard-coded API smoke-test sentences were replaced with newly written synthetic text. **Code may display private data if executed on an authorized local dataset**, so clear outputs again before any subsequent GitHub commit.

## Inputs expected locally (NOT included in the repository)

Place **authorized** files under a local `private_data/` folder (ignored by `.gitignore`):

- `candidate_pool_200.xlsx` — your labeled source candidate pool used by the notebook (originally 200 rows before duplicate/overlap audit).
- `heldout_gold_400.xlsx` — the 400-review held-out **reference labels and review texts** used for evaluation (never placed in prompts together).
- `human_annotations_400.xlsx` — **separate independent human classifications** of the same 400 held-out review IDs, evaluated against the gold standard.

The notebook expects the same column names and schema as the research experiment; the above names are placeholders for your own authorized input files. Additional intermediate files are created in `outputs/` (also ignored). If you did not receive these files legitimately, do **not** download or redistribute them from this repository.

## Setup

1. Install Python 3.10+ and Jupyter Notebook/JupyterLab.
2. In a terminal in the repository directory, run:

   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # macOS/Linux: source .venv/bin/activate
   python -m pip install -r requirements.txt
   jupyter lab
   ```

3. Provide the three **authorized** local input files in `private_data/` if you intend to reproduce data-dependent steps. The notebook is **not executable end-to-end without them** and without its original intermediate state/restarting points.
4. Only to run new paid API experiments, set `OPENAI_API_KEY` in your environment **locally**. Never paste a secret into the notebook or commit `.env` or its outputs.
5. Open `arabic_absa_experiment_code_only.ipynb` and inspect each cell before execution. Some cells use Batch endpoints and may incur costs; historical Batch/File IDs have been redacted and must not be reused.

## Prompt and experiment details

The notebook contains the Arabic task instructions, strict six-category JSON output schema, demonstration-selection implementations, batch construction/inference code, and metrics/paired bootstrap analyses. Five demonstrations are **fixed for every review within each few-shot experimental condition** (not selected separately for every test input).

## Releasing code vs. releasing data

- Publishing this code does **not** grant permission to share the source reviews or annotations.
- Do not include `private_data/`, `outputs/`, `*.ipynb_checkpoints/`, CSV/XLSX/JSONL/Parquet files, raw requests/responses, or `.env` files in commits.
- Use `python verify_release.py` before every upload.
- Consult your journal's data/code policies and any applicable license restrictions. A software license has deliberately **not** been added to this repository; select one only after confirming that you have rights to license all included code.

## Repository status

**Sanitized code archive for review.** Saved notebook outputs removed and private paths replaced. This release has been statically checked but **not end-to-end executed or scientifically revalidated** against the restricted dataset.
