# Dataset provenance and annotation roles (no data distributed)

This repository provides **research code only**. The underlying **AraMABSA** dataset of **1,721 Arabic hotel reviews** was developed and described in the researchers' earlier work, prior to the experiments implemented here. The dataset is **not newly released in this repository**; cite its original publication when reusing the data.

## Original AraMABSA publication

Alkatheri, S.; Alahmadi, D.; Almatrafi, O. Arabic Multimodal Dataset for Aspect-Based Sentiment Analysis. *Applied Sciences* **2026**, *16*(20), 9999. https://doi.org/10.3390/app16209999

## Metadata access and redistribution restrictions

The AraMABSA metadata record is available through IEEE DataPort at https://doi.org/10.21227/5kq4-mm49. Sign in to IEEE DataPort and use the dataset-files section to access the deposited metadata. The downloadable archive contains metadata only, not the underlying review texts or the complete annotated dataset. The record displays a Creative Commons Attribution license; this must not be interpreted as permission to redistribute third-party Booking.com content. Access to the restricted source data and study-specific annotations requires appropriate authorization and is not provided by either this metadata deposit or this code repository.

## How the existing dataset was used in the current study

| Role | Reviews | Annotation source and purpose |
| --- | ---: | --- |
| Held-out evaluation set | 400 | Gold-standard reference labels, independently annotated by two annotators and adjudicated to resolve disagreements; used **for evaluation only**, not as labeled model demonstrations. |
| Independent human comparison | Same 400 | A **separate independent human annotator** labeled the held-out reviews; those annotations were treated as human predictions and compared **against** the gold standard, not used to define it. |
| Remaining dataset | 1,321 | Source of demonstration candidates, fully separate from held-out reviews. |
| Initial demonstration candidates | 200 | Selected from the remaining dataset using a two-stage sampling procedure. |
| Final demonstration-selection pool | 195 | Result after duplicate/overlap/near-duplicate auditing. Used to select globally fixed five-shot sets. |

The model received the **review text** for each held-out case; **gold reference labels and independent human predictions were not supplied to the model as prompt labels**. Five-shot demonstrations were selected only from the final 195-candidate pool.

## What is deliberately not provided

No raw Booking.com review texts, original AraMABSA dataset records, selected demonstration review texts, gold annotations, independent human annotations, saved prompts/model responses, or review-level predictions are included in the repository. No access to the restricted reviews is implied by the availability of this code.

The filenames mentioned in `README.md` are **placeholders for local, authorized files**, not downloadable public dataset links. Avoid committing any dataset or notebook outputs. Review the dataset's applicable rights and access terms independently.

## Reproducibility scope

The released notebook makes the algorithmic implementation inspectable; **end-to-end reproduction requires authorized access to the underlying restricted dataset and the study-specific held-out reference/human annotations**. The original notebook was a research workflow with intermediate/recovery steps, not a fully validated one-command reproducibility package. The cleaned notebook was not rerun on private data.
