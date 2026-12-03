"""Reproduce evaluation metrics and statistical comparisons.

Run:
    python run_analysis.py authorized_data.npz output_dir

The NPZ file must contain:
    validation_ids: ordered evaluation identifiers
    gold: 400 x 6 integer annotation matrix
    One 400 x 6 prediction matrix per configuration.

Use only data for which access is authorized.
"""

from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

from evaluation import (
    evaluate_absa,
    evaluate_per_aspect,
    evaluate_frequency_groups
)

from bootstrap import (
    paired_indices,
    review_weights,
    bootstrap_metrics,
    frequency_metrics,
    paired_contrast
)


def load_indices(plan, root):

    result = {}

    n = plan["evaluation_reviews"]
    b = plan["bootstrap_replicates"]

    for name, settings in plan["sampling"].items():

        method = settings["method"]
        seed = settings["seed"]

        if method == "sequential_int64":

            indices = paired_indices(n, seed, b)

        elif method == "sequential_int32":

            rng = np.random.default_rng(seed)

            indices = np.stack([

                rng.integers(
                    0, n,
                    size=n,
                    dtype=np.int32
                )

                for _ in range(b)

            ])

        elif method == "saved_indices":

            indices = np.load(
                Path(root) / settings["filename"],
                allow_pickle=False
            )

        else:

            raise ValueError(
                f"Unknown sampling method: {method}"
            )

        assert indices.shape == (b, n)

        result[name] = indices

    return result


def run_analysis(gold, predictions, plan, indices):

    gold = np.asarray(gold)

    assert gold.shape == (
        plan["evaluation_reviews"],
        len(plan["aspect_order"])
    )

    required = {

        name

        for members in plan["groups"].values()

        for name in members

    }

    assert required.issubset(predictions)

    points = {}

    frequency_points = {}

    aspect_tables = []

    for name in sorted(required):

        pred = predictions[name]

        points[name] = evaluate_absa(
            gold, pred
        )

        frequency_points[name] = (
            evaluate_frequency_groups(
                gold,
                pred,
                plan["frequent_indices"],
                plan["minority_indices"]
            )
        )

        table = evaluate_per_aspect(
            gold, pred
        )

        table.insert(
            0, "configuration", name
        )

        aspect_tables.append(table)

    weights = {

        name: review_weights(
            draw,
            len(gold)
        )

        for name, draw in indices.items()

    }

    cache = {}

    def group_values(group, sample, metric):

        members = plan["groups"][group]

        frequency = metric in {

            "acd_frequent",
            "acd_minority",
            "acd_gap",
            "acsc_frequent",
            "acsc_minority",
            "acsc_gap"

        }

        point_source = (

            frequency_points

            if frequency

            else points

        )

        distributions = []

        for name in members:

            key = (
                sample,
                name,
                frequency
            )

            if key not in cache:

                function = (

                    frequency_metrics

                    if frequency

                    else bootstrap_metrics

                )

                cache[key] = function(

                    gold,

                    predictions[name],

                    weights[sample]

                )

            distributions.append(
                cache[key][metric]
            )

        point = float(np.mean([

            point_source[name][metric]

            for name in members

        ]))

        draws = np.mean(
            np.stack(distributions),
            axis=0
        )

        return point, draws

    contrast_rows = []

    for spec in plan["comparisons"]:

        metric = spec["metric"]

        point_a, draws_a = group_values(

            spec["group_a"],

            spec["sampling_family"],

            metric

        )

        if spec["reference_zero"]:

            point_b = 0.0
            draws_b = np.zeros_like(draws_a)

        else:

            point_b, draws_b = group_values(

                spec["group_b"],

                spec["sampling_family"],

                metric

            )

        result = paired_contrast(

            point_a,
            point_b,

            draws_a,
            draws_b,

            spec["family_size"]

        )

        contrast_rows.append({

            "family": spec["family"],

            "comparison": spec["comparison"],

            "metric": metric,

            **result

        })

    overall = pd.DataFrame.from_dict(
        points,
        orient="index"
    )

    overall.index.name = "configuration"

    per_aspect = pd.concat(
        aspect_tables,
        ignore_index=True
    )

    contrasts = pd.DataFrame(
        contrast_rows
    )

    family_summary = (

        contrasts.groupby("family")

        .agg(

            contrasts=("metric", "size"),

            conventional_excludes_zero=(
                "ci95_excludes_zero", "sum"
            ),

            adjusted_excludes_zero=(
                "adjusted_excludes_zero", "sum"
            ),

            adjusted_CI=(
                "adjusted_confidence_percent",
                "first"
            )

        )

    )

    return {

        "overall": overall,

        "per_aspect": per_aspect,

        "contrasts": contrasts,

        "family_summary": family_summary

    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("data_npz")
    parser.add_argument("output_dir")

    args = parser.parse_args()

    root = Path(__file__).resolve().parent

    with (root / "analysis_plan.json").open(
        encoding="utf-8"
    ) as handle:

        plan = json.load(handle)

    expected_ids = pd.read_csv(

        root / "eval.csv",

        encoding="utf-8-sig",

        dtype=str

    )["validation_id"].sort_values().tolist()

    with np.load(

        args.data_npz,

        allow_pickle=False

    ) as data:

        actual_ids = data[
            "validation_ids"
        ].astype(str).tolist()

        assert actual_ids == expected_ids, (
            "Evaluation identifier order differs."
        )

        gold = data["gold"]

        required = {

            name

            for members in plan["groups"].values()

            for name in members

        }

        predictions = {

            name: data[name]

            for name in required

        }

    indices = load_indices(plan, root)

    results = run_analysis(

        gold,
        predictions,
        plan,
        indices

    )

    output = Path(args.output_dir)

    # Prevent accidental replacement of existing results.

    output.mkdir(
        parents=True,
        exist_ok=False
    )

    for name, table in results.items():

        table.to_csv(

            output / f"{name}.csv",

            encoding="utf-8-sig",

            index=name in {
                "overall",
                "family_summary"
            }

        )

    print("Evaluation and statistical analysis complete.")


if __name__ == "__main__":
    main()
