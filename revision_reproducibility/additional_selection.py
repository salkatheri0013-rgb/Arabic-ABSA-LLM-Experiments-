"""Additional demonstration-selection experiments.

Reproduce sensitivity configurations and query-dependent
retrieval using text-derived features and aligned embeddings.

No human sentiment labels are needed during selection.
"""

import numpy as np

from selection import (
    select_random,
    select_keyword,
    select_semantic
)


def sample_candidate_subset(pool, seed, size=156):

    pool = pool.sort_values(
        "candidate_id"
    ).reset_index(drop=True)

    assert pool["candidate_id"].is_unique
    assert len(pool) >= size

    rng = np.random.default_rng(seed)

    positions = rng.choice(
        len(pool),
        size=size,
        replace=False
    )

    return sorted(
        pool.iloc[positions]["candidate_id"].tolist()
    )


def build_sensitivity_sets(
    pool,
    embeddings,
    original_sets,
    subset_memberships
):

    pool = pool.sort_values(
        "candidate_id"
    ).reset_index(drop=True)

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    assert embeddings.shape == (len(pool), 384)

    reconstructed = {}

    # Experiment A: matched candidate-pool subsets.

    for subset_seed in [101, 202, 303]:

        members = set(
            subset_memberships[f"pool_{subset_seed}"]
        )

        positions = np.flatnonzero(
            pool["candidate_id"].isin(members).to_numpy()
        )

        subset = pool.iloc[
            positions
        ].reset_index(drop=True)

        subset_embeddings = embeddings[positions]

        assert len(subset) == 156

        reconstructed[f"A_R_{subset_seed}"] = (
            select_random(subset, seed=11)
        )

        reconstructed[f"A_K_{subset_seed}"] = (
            select_keyword(subset)[0]
        )

        reconstructed[f"A_S_{subset_seed}"] = (
            select_semantic(
                subset,
                subset_embeddings,
                seed=20260805
            )
        )

    # Experiment B: semantic clustering seeds.

    for seed in [20260806, 20260807]:

        reconstructed[f"B_S_{seed}"] = (
            select_semantic(
                pool,
                embeddings,
                seed=seed
            )
        )

    # Experiment C: demonstration order.

    references = {
        "R": "random_seed_11",
        "K": "keyword_fixed_5",
        "S": "semantic_fixed_5"
    }

    permutation = [2, 0, 4, 1, 3]

    for strategy, reference in references.items():

        original = list(original_sets[reference])

        reconstructed[f"C_{strategy}_reverse"] = (
            original[::-1]
        )

        reconstructed[f"C_{strategy}_permute"] = [
            original[index]
            for index in permutation
        ]

    return reconstructed


def cosine_matrix(query_embeddings, candidate_embeddings):

    queries = np.asarray(
        query_embeddings,
        dtype=np.float64
    )

    candidates = np.asarray(
        candidate_embeddings,
        dtype=np.float64
    )

    query_norms = np.linalg.norm(
        queries,
        axis=1,
        keepdims=True
    )

    candidate_norms = np.linalg.norm(
        candidates,
        axis=1,
        keepdims=True
    )

    assert np.all(query_norms > 0)
    assert np.all(candidate_norms > 0)

    queries = queries / query_norms
    candidates = candidates / candidate_norms

    return queries @ candidates.T


def retrieve_top5(
    candidate_ids,
    query_ids,
    query_embeddings,
    candidate_embeddings,
    flagged_pairs
):
    """Rank eligible candidates by descending cosine similarity.

    Candidate and query identifiers must align with their
    respective embedding rows.

    flagged_pairs contains previously screened candidate-query
    identifier pairs to exclude from retrieval.
    """

    candidate_ids = np.asarray(candidate_ids, dtype=str)
    query_ids = np.asarray(query_ids, dtype=str)

    assert len(set(candidate_ids)) == len(candidate_ids)
    assert len(set(query_ids)) == len(query_ids)

    scores = cosine_matrix(
        query_embeddings,
        candidate_embeddings
    )

    assert scores.shape == (
        len(query_ids),
        len(candidate_ids)
    )

    flagged_pairs = set(
        (str(query_id), str(candidate_id))
        for query_id, candidate_id in flagged_pairs
    )

    candidate_lookup = {
        cid: index
        for index, cid in enumerate(candidate_ids)
    }

    query_lookup = {
        qid: index
        for index, qid in enumerate(query_ids)
    }

    eligible = np.ones(
        scores.shape,
        dtype=bool
    )

    for query_id, candidate_id in flagged_pairs:

        eligible[
            query_lookup[query_id],
            candidate_lookup[candidate_id]
        ] = False

    results = []

    for query_index, query_id in enumerate(query_ids):

        ranked = np.lexsort((
            candidate_ids,
            -scores[query_index]
        ))

        selected = ranked[
            eligible[query_index, ranked]
        ][:5]

        assert len(selected) == 5

        for rank, candidate_index in enumerate(
            selected, start=1
        ):

            results.append({
                "validation_id": str(query_id),
                "rank": rank,
                "candidate_id": str(
                    candidate_ids[candidate_index]
                )
            })

    return results, scores, eligible
