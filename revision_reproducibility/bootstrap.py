"""Paired review-level bootstrap for Arabic ABSA.

Each review is sampled as a complete aspect-label vector.
The same sampled review indices are used for all conditions
within an inferential comparison family.

Sentiment classes 1, 2, and 3 are always retained.
Undefined metric ratios are assigned zero.

Family statistics are calculated by averaging individual
configuration metrics within each bootstrap replicate.
"""

import numpy as np

N_BOOTSTRAP = 10000

HISTORICAL_SEEDS = {
    "zero_vs_few": 20260812,
    "human_vs_llm": 20260813,
    "frequency": 20260810,
    "additional": 20261130
}

FAMILY_SIZES = {
    "zero_vs_few": 15,
    "human_vs_llm": 20,
    "frequency": 24,
    "sensitivity": 65,
    "retrieval": 24,
    "transformer": 30,
    "zero_frequency": 2
}

PRIMARY_METRICS = [
    "acd_macro_f1",
    "acd_micro_f1",
    "acd_micro_recall",
    "acsc_macro_f1_gold",
    "acsc_macro_f1_detected"
]

EXTENDED_METRICS = PRIMARY_METRICS + ["emr"]


def paired_indices(n_reviews, seed, n_bootstrap=10000):
    """Reproduce the historical sequential sampling method."""

    rng = np.random.default_rng(seed)

    return np.stack([

        rng.integers(
            low=0,
            high=n_reviews,
            size=n_reviews
        )

        for _ in range(n_bootstrap)

    ])


def review_weights(indices, n_reviews):

    indices = np.asarray(indices)

    assert indices.ndim == 2

    assert indices.shape[1] == n_reviews

    assert np.issubdtype(indices.dtype, np.integer)

    assert indices.min() >= 0
    assert indices.max() < n_reviews

    weights = np.stack([

        np.bincount(
            row,
            minlength=n_reviews
        )

        for row in indices

    ])

    assert np.all(
        weights.sum(axis=1) == n_reviews
    )

    return weights.astype(np.float64)


def divide(numerator, denominator):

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


def bootstrap_metrics(gold, pred, weights):

    gold = np.asarray(gold)
    pred = np.asarray(pred)
    weights = np.asarray(weights, dtype=np.float64)

    assert gold.ndim == 2
    assert gold.shape == pred.shape
    assert weights.shape[1] == len(gold)

    assert np.isin(gold, [0, 1, 2, 3]).all()
    assert np.isin(pred, [0, 1, 2, 3]).all()

    assert np.all(weights >= 0)
    assert np.all(weights.sum(axis=1) > 0)

    g = gold != 0
    p = pred != 0

    def weighted_count(mask):

        return weights @ mask.astype(np.float64)

    # ACD counts per aspect category.

    tp = weighted_count(g & p)

    fp = weighted_count(~g & p)

    fn = weighted_count(g & ~p)

    result = {}

    result["acd_macro_f1"] = divide(

        2 * tp,

        2 * tp + fp + fn

    ).mean(axis=1)

    pooled_tp = tp.sum(axis=1)

    pooled_fp = fp.sum(axis=1)

    pooled_fn = fn.sum(axis=1)

    result["acd_micro_f1"] = divide(

        2 * pooled_tp,

        2 * pooled_tp + pooled_fp + pooled_fn

    )

    result["acd_micro_recall"] = divide(

        pooled_tp,

        pooled_tp + pooled_fn

    )

    # ACSC: retain all three sentiment classes.

    for scope, mask in [

        ("gold", g),

        ("detected", g & p)

    ]:

        class_f1 = []

        for label in [1, 2, 3]:

            label_tp = weighted_count(

                (
                    mask
                    & (gold == label)
                    & (pred == label)
                ).sum(axis=1)

            )

            label_fp = weighted_count(

                (
                    mask
                    & (gold != label)
                    & (pred == label)
                ).sum(axis=1)

            )

            label_fn = weighted_count(

                (
                    mask
                    & (gold == label)
                    & (pred != label)
                ).sum(axis=1)

            )

            class_f1.append(

                divide(

                    2 * label_tp,

                    2 * label_tp + label_fp + label_fn

                )

            )

        result[f"acsc_macro_f1_{scope}"] = (

            np.mean(
                np.stack(class_f1),
                axis=0
            )

        )

    result["emr"] = divide(

        weighted_count(
            np.all(gold == pred, axis=1)
        ),

        weights.sum(axis=1)

    )

    return result


def family_mean(distributions):

    distributions = list(distributions)

    assert len(distributions) > 0

    return {

        metric: np.mean(

            np.stack([
                item[metric]
                for item in distributions
            ]),

            axis=0

        )

        for metric in distributions[0]

    }


def frequency_metrics(gold, pred, weights):

    frequent = [0, 2, 5]
    minority = [1, 3, 4]

    f = bootstrap_metrics(

        gold[:, frequent],

        pred[:, frequent],

        weights

    )

    m = bootstrap_metrics(

        gold[:, minority],

        pred[:, minority],

        weights

    )

    return {

        "acd_frequent": f["acd_macro_f1"],

        "acd_minority": m["acd_macro_f1"],

        "acd_gap":

            f["acd_macro_f1"]
            - m["acd_macro_f1"],

        "acsc_frequent": f["acsc_macro_f1_gold"],

        "acsc_minority": m["acsc_macro_f1_gold"],

        "acsc_gap":

            f["acsc_macro_f1_gold"]
            - m["acsc_macro_f1_gold"]

    }


def percentile_intervals(differences, family_size):

    differences = np.asarray(
        differences,
        dtype=np.float64
    )

    assert differences.ndim == 1
    assert np.isfinite(differences).all()
    assert family_size >= 1

    alpha = 0.05

    adjusted_alpha = alpha / family_size

    conventional = np.percentile(

        differences,

        [2.5, 97.5]

    )

    adjusted = np.percentile(

        differences,

        [

            100 * adjusted_alpha / 2,

            100 * (1 - adjusted_alpha / 2)

        ]

    )

    return {

        "ci95_lower": float(conventional[0]),

        "ci95_upper": float(conventional[1]),

        "adjusted_ci_lower": float(adjusted[0]),

        "adjusted_ci_upper": float(adjusted[1]),

        "adjusted_confidence_percent":

            100 * (1 - adjusted_alpha),

        "ci95_excludes_zero":

            bool(
                conventional[0] > 0
                or conventional[1] < 0
            ),

        "adjusted_excludes_zero":

            bool(
                adjusted[0] > 0
                or adjusted[1] < 0
            )

    }


def paired_contrast(
    point_a,
    point_b,
    draws_a,
    draws_b,
    family_size
):

    draws_a = np.asarray(draws_a)
    draws_b = np.asarray(draws_b)

    assert draws_a.shape == draws_b.shape

    differences = draws_a - draws_b

    return {

        "point_difference": float(point_a - point_b),

        **percentile_intervals(
            differences,
            family_size
        )

    }
