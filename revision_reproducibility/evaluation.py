"""Evaluation metrics for Arabic aspect-based sentiment analysis.

Label mapping:
    0 = Absent
    1 = Negative
    2 = Neutral
    3 = Positive

Gold and prediction matrices must be aligned by review
identifier and aspect-category order.
"""

import numpy as np
import pandas as pd

ASPECTS = [
    "الخدمة",
    "الطعام",
    "الغرفة",
    "المرافق",
    "المناطق العامة",
    "الموقع"
]

SENTIMENT_LABELS = [1, 2, 3]


def validate_matrices(gold, pred):

    gold = np.asarray(gold)
    pred = np.asarray(pred)

    assert gold.ndim == 2
    assert pred.ndim == 2
    assert gold.shape == pred.shape
    assert gold.shape[0] > 0
    assert gold.shape[1] > 0
    assert np.isin(gold, [0, 1, 2, 3]).all()
    assert np.isin(pred, [0, 1, 2, 3]).all()

    return gold.astype(np.int64), pred.astype(np.int64)


def safe_divide(numerator, denominator):

    numerator = np.asarray(
        numerator, dtype=np.float64
    )

    denominator = np.asarray(
        denominator, dtype=np.float64
    )

    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator != 0
    )


def evaluate_absa(gold, pred):

    gold, pred = validate_matrices(gold, pred)

    gold_present = gold != 0
    pred_present = pred != 0

    detected = gold_present & pred_present

    tp = detected.sum(axis=0)

    fp = (
        ~gold_present & pred_present
    ).sum(axis=0)

    fn = (
        gold_present & ~pred_present
    ).sum(axis=0)

    result = {

        "acd_macro_precision":
            float(safe_divide(tp, tp + fp).mean()),

        "acd_macro_recall":
            float(safe_divide(tp, tp + fn).mean()),

        "acd_macro_f1":
            float(
                safe_divide(
                    2 * tp,
                    2 * tp + fp + fn
                ).mean()
            ),

        "acd_micro_precision":
            float(
                safe_divide(
                    tp.sum(),
                    tp.sum() + fp.sum()
                )
            ),

        "acd_micro_recall":
            float(
                safe_divide(
                    tp.sum(),
                    tp.sum() + fn.sum()
                )
            ),

        "acd_micro_f1":
            float(
                safe_divide(
                    2 * tp.sum(),
                    2 * tp.sum() + fp.sum() + fn.sum()
                )
            )

    }

    # ACSC: two evaluation scopes.
    # Fixed sentiment labels are retained even when
    # a sentiment class is absent in the sample.

    masks = {
        "gold": gold_present,
        "detected": detected
    }

    for scope, mask in masks.items():

        true_labels = gold[mask]
        predicted_labels = pred[mask]

        sentiment_f1 = []

        for label in SENTIMENT_LABELS:

            sentiment_tp = (
                (true_labels == label)
                & (predicted_labels == label)
            ).sum()

            sentiment_fp = (
                (true_labels != label)
                & (predicted_labels == label)
            ).sum()

            sentiment_fn = (
                (true_labels == label)
                & (predicted_labels != label)
            ).sum()

            f1 = safe_divide(
                2 * sentiment_tp,
                2 * sentiment_tp
                + sentiment_fp
                + sentiment_fn
            )

            sentiment_f1.append(float(f1))

        result[f"acsc_macro_f1_{scope}"] = (
            float(np.mean(sentiment_f1))
        )

        result[f"acsc_accuracy_{scope}"] = float(

            safe_divide(

                (true_labels == predicted_labels).sum(),

                len(true_labels)

            )

        )

    # Exact match ratio at review level.

    result["emr"] = float(
        np.all(gold == pred, axis=1).mean()
    )

    # Joint aspect-category and sentiment classification.
    # Wrong sentiment contributes both FP and FN.

    joint_tp = int(
        ((gold == pred) & gold_present).sum()
    )

    joint_fp = int(pred_present.sum()) - joint_tp

    joint_fn = int(gold_present.sum()) - joint_tp

    result["joint_micro_precision"] = float(

        safe_divide(
            joint_tp,
            joint_tp + joint_fp
        )

    )

    result["joint_micro_recall"] = float(

        safe_divide(
            joint_tp,
            joint_tp + joint_fn
        )

    )

    result["joint_micro_f1"] = float(

        safe_divide(
            2 * joint_tp,
            2 * joint_tp + joint_fp + joint_fn
        )

    )

    return result


def evaluate_per_aspect(gold, pred):

    gold, pred = validate_matrices(gold, pred)

    assert gold.shape[1] == len(ASPECTS)

    rows = []

    for j, aspect in enumerate(ASPECTS):

        g = gold[:, j] != 0
        p = pred[:, j] != 0

        tp = int((g & p).sum())
        fp = int((~g & p).sum())
        fn = int((g & ~p).sum())
        tn = int((~g & ~p).sum())

        rows.append({

            "aspect": aspect,

            "gold_support": int(g.sum()),

            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,

            "precision":
                float(safe_divide(tp, tp + fp)),

            "recall":
                float(safe_divide(tp, tp + fn)),

            "f1":
                float(
                    safe_divide(
                        2 * tp,
                        2 * tp + fp + fn
                    )
                )

        })

    return pd.DataFrame(rows)


def evaluate_frequency_groups(
    gold,
    pred,
    frequent_indices,
    minority_indices
):

    gold, pred = validate_matrices(gold, pred)

    frequent_indices = list(frequent_indices)
    minority_indices = list(minority_indices)

    assert len(frequent_indices) > 0
    assert len(minority_indices) > 0

    assert set(frequent_indices).isdisjoint(
        minority_indices
    )

    assert set(frequent_indices + minority_indices) == (
        set(range(gold.shape[1]))
    )

    frequent = evaluate_absa(

        gold[:, frequent_indices],

        pred[:, frequent_indices]

    )

    minority = evaluate_absa(

        gold[:, minority_indices],

        pred[:, minority_indices]

    )

    return {

        "acd_frequent":
            frequent["acd_macro_f1"],

        "acd_minority":
            minority["acd_macro_f1"],

        "acd_gap":
            frequent["acd_macro_f1"]
            - minority["acd_macro_f1"],

        "acsc_frequent":
            frequent["acsc_macro_f1_gold"],

        "acsc_minority":
            minority["acsc_macro_f1_gold"],

        "acsc_gap":
            frequent["acsc_macro_f1_gold"]
            - minority["acsc_macro_f1_gold"]

    }


def aggregate_family(gold, prediction_matrices):

    rows = [

        evaluate_absa(gold, pred)

        for pred in prediction_matrices

    ]

    assert len(rows) > 0

    table = pd.DataFrame(rows)

    return pd.DataFrame({

        "mean": table.mean(axis=0),

        "sample_sd": table.std(
            axis=0, ddof=1
        )

    })
