"""Reproduce the original demonstration-selection strategies.

Selection uses text representations and candidate identifiers.
Human sentiment annotations are not required.
"""

import math
import numpy as np
import pandas as pd

ASPECT_COLUMNS = [
    "الخدمة",
    "الطعام",
    "الغرفة",
    "المرافق",
    "المناطق العامة",
    "الموقع"
]

SEMANTIC_MODEL_NAME = "intfloat/multilingual-e5-small"

SEMANTIC_MODEL_REVISION = (
    "614241f622f53c4eeff9890bdc4f31cfecc418b3"
)

SEMANTIC_PREFIX = "query: "
SEMANTIC_BATCH_SIZE = 16
SEMANTIC_SEED = 20260805
SEMANTIC_N_INIT = 50

ASPECT_KEYWORD_CONFIG = {
    "الخدمة": {
        "phrases": [
            "طاقم العمل",
            "موظفي الاستقبال",
            "موظفين الاستقبال",
            "خدمة الغرف",
            "تسجيل الوصول",
            "تسجيل الدخول",
            "سرعة الاستجابة",
            "حسن الاستقبال",
            "حسن التعامل",
        ],
        "stems": [
            "خدم",
            "موظف",
            "طاقم",
            "استقبال",
            "تعامل",
            "متعاون",
            "ضياف",
            "حجز",
            "عامل",
        ],
    },

    "الطعام": {
        "phrases": [
            "خدمة الطعام",
            "وجبة الافطار",
            "وجبة الفطور",
            "مطعم الفندق",
            "بوفيه الافطار",
            "بوفيه الفطور",
        ],
        "stems": [
            "طعام",
            "اكل",
            "فطور",
            "افطار",
            "مطعم",
            "بوفيه",
            "وجب",
            "قهو",
            "كافيه",
            "مقهي",
            "مشروب",
            "عشاء",
            "غداء",
            "مطبخ",
            "مخبز",
        ],
    },

    "الغرفة": {
        "phrases": [
            "خدمة الغرف",
            "حجم الغرفة",
            "نظافة الغرفة",
            "دورة المياه",
            "غرفة النوم",
        ],
        "stems": [
            "غرف",
            "سرير",
            "فراش",
            "حمام",
            "جناح",
            "شقة",
            "اثاث",
            "مكيف",
            "تكييف",
            "نافذ",
            "وساد",
            "منشف",
            "دولاب",
            "تلفزيون",
        ],
    },

    "المرافق": {
        "phrases": [
            "صالة رياضية",
            "نادي رياضي",
            "مواقف السيارات",
            "العاب الاطفال",
            "نادي الاطفال",
            "kids club",
            "خدمة النقل",
            "خدمة الباص",
            "واي فاي",
        ],
        "stems": [
            "مرفق",
            "مرافق",
            "مسبح",
            "نادي",
            "سبا",
            "spa",
            "ساونا",
            "جيم",
            "gym",
            "موقف",
            "مصعد",
            "انترنت",
            "باص",
            "نقل",
            "العاب",
            "شاطئ",
        ],
    },

    "المناطق العامة": {
        "phrases": [
            "المناطق العامة",
            "الاماكن العامة",
            "صالة الاستقبال",
            "جلسات خارجية",
            "جلسات الفندق",
            "مدخل الفندق",
            "سطح الفندق",
            "roof top",
        ],
        "stems": [
            "لوبي",
            "بهو",
            "ممر",
            "حديق",
            "جلس",
            "صالة",
            "ساحة",
            "مدخل",
            "سطح",
            "تراس",
        ],
    },

    "الموقع": {
        "phrases": [
            "موقع الفندق",
            "قريب من الحرم",
            "بعيد عن الحرم",
            "سهولة الوصول",
            "وسط المدينة",
            "قريب من المطار",
            "بعيد عن المطار",
        ],
        "stems": [
            "موقع",
            "قريب",
            "قرب",
            "بعيد",
            "مساف",
            "وصول",
            "حرم",
            "منطقة",
            "شارع",
            "مطار",
        ],
    },
}

FINAL_SENTIMENT_KEYWORD_CONFIG = {
    "negative": {
        "label": 1,

        "phrases": [
            # Spaced negation forms
            "لا يوجد",
            "لا توجد",
            "لم يعجب",
            "لم تعجب",
            "غير نظيف",
            "غير نظيفة",
            "غير مريح",
            "غير مريحة",
            "لا انصح",
            "لا يستحق",

            # Attached negation forms common in Arabic reviews
            "لايوجد",
            "لاتوجد",
            "لميعجب",
            "لمتعجب",

            # Explicit negative sentiment
            "سيء جدا",
            "سيئ جدا",
            "سيئة جدا",
            "سي للغايه",
            "سيئ للغايه",
            "سيئة للغايه",
            "خدمة سيئة",
            "الخدمة سيئة",
            "تعامل سيء",
            "التعامل سيء",

            # Context-specific negative location expressions
            "بعيد عن الحرم",
            "بعيد عن الخدمات",
            "بعيد عن وسط المدينه",
            "بعيد عن وسط المدينة",
        ],

        "stems": [
            "سيء",
            "سيئ",
            "سيئه",
            "سيئة",
            "قذر",
            "وسخ",
            "ضيق",
            "مزعج",
            "بطي",
            "قديم",
            "عطل",
            "مشكل",
            "ناقص",
            "ضعيف",
            "رديء",
        ],
    },

    "neutral": {
        "label": 2,

        "phrases": [
            "لا باس",
            "لا بأس",
            "جيد نوعا ما",
            "ليس سيئا",
            "ليس سيئ",
            "ليس سيء",
        ],

        "stems": [
            "عادي",
            "مقبول",
            "متوسط",
        ],
    },

    "positive": {
        "label": 3,

        "phrases": [
            "جيد جدا",
            "ممتاز جدا",
            "رائع جدا",
            "جميل جدا",
            "انصح به",
            "فوق الممتاز",
            "لا غلطة",

            # Context-specific positive location expressions
            "قريب من الحرم",
            "قريب من الخدمات",
            "قريب من وسط المدينه",
            "قريب من وسط المدينة",
        ],

        "stems": [
            "ممتاز",
            "رائع",
            "جميل",
            "نظيف",
            "مريح",
            "راقي",
            "فخم",
            "مميز",
            "حلو",
            "سريع",
            "متعاون",
            "هادئ",
            "افضل",
            "احسن",
            "مذهل",
            "خرافي",
            "جيد",
            "زين",
            "لطيف",
        ],
    },
}

ARABIC_PREFIXES = [
    "وال",
    "فال",
    "بال",
    "كال",
    "لل",
    "ال",
    "و",
    "ف",
    "ب",
    "ك",
    "ل",
]

def token_variants(token):
    """
    Produce conservative variants for Arabic words with
    common attached conjunctions, prepositions, and ال.
    """

    token = str(token).strip()
    variants = {token}

    for prefix in ARABIC_PREFIXES:
        if token.startswith(prefix):
            remainder = token[len(prefix):]

            if len(remainder) >= 3:
                variants.add(remainder)

                if remainder.startswith("ال") and len(remainder) > 4:
                    variants.add(remainder[2:])

    return variants

def match_keyword_config(text, config):
    """
    Return the phrases and stems matched in one normalized text.
    """

    text = str(text)
    padded_text = f" {text} "
    tokens = text.split()

    matched_phrases = [
        phrase
        for phrase in config["phrases"]
        if f" {phrase} " in padded_text
    ]

    matched_stems = set()

    for token in tokens:
        variants = token_variants(token)

        for stem in config["stems"]:
            if any(
                variant.startswith(stem)
                for variant in variants
            ):
                matched_stems.add(stem)

    return sorted(
        set(matched_phrases).union(matched_stems)
    )

def calculate_idf_weights(feature_series):
    """
    Calculate smoothed inverse-document-frequency weights.
    """

    number_of_documents = len(feature_series)

    document_frequency = {}

    for feature_set in feature_series:
        for feature in set(feature_set):
            document_frequency[feature] = (
                document_frequency.get(feature, 0) + 1
            )

    weights = {}

    for feature, frequency in document_frequency.items():
        weights[feature] = (
            math.log(
                (number_of_documents + 1)
                / (frequency + 1)
            )
            + 1.0
        )

    return document_frequency, weights

def select_random(pool, seed, n=5):
    """Sample without replacement in stable candidate-ID order."""

    pool = pool.sort_values(
        "candidate_id"
    ).reset_index(drop=True)

    assert pool["candidate_id"].is_unique
    assert len(pool) >= n

    rng = np.random.default_rng(seed)

    positions = rng.choice(
        len(pool),
        size=n,
        replace=False
    )

    return pool.iloc[
        positions
    ]["candidate_id"].tolist()


def select_keyword(pool, n=5):
    """Text-only greedy IDF-weighted lexical coverage."""

    pool = pool[
        ["candidate_id", "prompt_text", "keyword_text"]
    ].sort_values(
        "candidate_id"
    ).reset_index(drop=True)

    assert pool["candidate_id"].is_unique

    eligible = []

    for row in pool.to_dict("records"):

        text = row["keyword_text"]

        categories = set()
        cues = set()

        aspect_found = False
        sentiment_found = False

        for aspect in ASPECT_COLUMNS:

            matches = match_keyword_config(
                text,
                ASPECT_KEYWORD_CONFIG[aspect]
            )

            if matches:

                aspect_found = True

                categories.add(
                    f"aspect::{aspect}"
                )

                cues.update(

                    f"aspect::{aspect}::{cue}"

                    for cue in matches

                )

        for sentiment, config in (
            FINAL_SENTIMENT_KEYWORD_CONFIG.items()
        ):

            matches = match_keyword_config(
                text, config
            )

            if matches:

                sentiment_found = True

                categories.add(
                    f"sentiment::{sentiment}"
                )

                cues.update(

                    f"sentiment::{sentiment}::{cue}"

                    for cue in matches

                )

        if aspect_found and sentiment_found:

            eligible.append({

                "candidate_id": row["candidate_id"],

                "category_features": categories,

                "cue_features": cues,

                "word_count": len(
                    row["prompt_text"].split()
                ),

                "character_count": len(
                    row["prompt_text"]
                )

            })

    assert len(eligible) >= n

    category_df, category_weights = (
        calculate_idf_weights(
            [
                row["category_features"]
                for row in eligible
            ]
        )
    )

    cue_df, cue_weights = calculate_idf_weights(
        [
            row["cue_features"]
            for row in eligible
        ]
    )

    covered_categories = set()
    covered_cues = set()

    remaining = eligible.copy()
    selected = []

    for _ in range(n):

        def ranking(row):

            new_categories = (

                row["category_features"]
                - covered_categories

            )

            new_cues = (

                row["cue_features"]
                - covered_cues

            )

            category_gain = sum(

                category_weights[feature]

                for feature in new_categories

            )

            cue_gain = sum(

                cue_weights[feature]

                for feature in new_cues

            )

            return (

                -category_gain,

                -len(new_categories),

                -cue_gain / max(
                    row["word_count"], 1
                ),

                -cue_gain,

                -len(new_cues),

                row["word_count"],

                row["character_count"],

                row["candidate_id"]

            )

        winner = min(
            remaining,
            key=ranking
        )

        selected.append(
            winner["candidate_id"]
        )

        covered_categories.update(
            winner["category_features"]
        )

        covered_cues.update(
            winner["cue_features"]
        )

        remaining.remove(winner)

    diagnostics = {

        "eligible_candidates": len(eligible),

        "covered_category_features": len(
            covered_categories
        ),

        "covered_cue_features": len(
            covered_cues
        ),

        "selected_word_count": sum(

            row["word_count"]

            for row in eligible

            if row["candidate_id"] in selected

        )

    }

    return selected, diagnostics


def generate_semantic_embeddings(pool, device="cpu"):
    """Generate normalized embeddings with the pinned E5 model.

    This function requires the specified model to be available.
    Embeddings are returned in ascending candidate-ID order.
    """

    import random
    import torch

    from sentence_transformers import SentenceTransformer

    pool = pool.sort_values(
        "candidate_id"
    ).reset_index(drop=True)

    random.seed(SEMANTIC_SEED)
    np.random.seed(SEMANTIC_SEED)
    torch.manual_seed(SEMANTIC_SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEMANTIC_SEED)

    if hasattr(torch, "use_deterministic_algorithms"):

        torch.use_deterministic_algorithms(
            True,
            warn_only=True
        )

    model = SentenceTransformer(

        SEMANTIC_MODEL_NAME,

        revision=SEMANTIC_MODEL_REVISION,

        device=device

    )

    texts = [

        SEMANTIC_PREFIX + str(text)

        for text in pool["semantic_text"]

    ]

    embeddings = model.encode(

        texts,

        batch_size=SEMANTIC_BATCH_SIZE,

        convert_to_numpy=True,

        normalize_embeddings=True,

        device=device

    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    assert embeddings.shape == (
        len(pool), 384
    )

    return embeddings


def select_semantic(
    pool,
    embeddings,
    seed=SEMANTIC_SEED,
    n=5
):
    """Select one cosine-nearest representative per cluster.

    The input embedding rows must correspond to ascending
    candidate-ID order.
    """

    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits

    pool = pool.sort_values(
        "candidate_id"
    ).reset_index(drop=True)

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    assert pool["candidate_id"].is_unique

    assert embeddings.shape == (
        len(pool), 384
    )

    assert np.allclose(

        np.linalg.norm(embeddings, axis=1),

        1.0,

        atol=1e-4

    )

    kmeans = KMeans(

        n_clusters=n,

        random_state=seed,

        n_init=SEMANTIC_N_INIT

    )

    with threadpool_limits(limits=1):

        cluster_labels = kmeans.fit_predict(
            embeddings
        )

    cluster_centers = np.asarray(

        kmeans.cluster_centers_,

        dtype=np.float32

    )

    representatives = []

    for cluster in range(n):

        indices = np.where(
            cluster_labels == cluster
        )[0]

        assert len(indices) > 0

        centroid = cluster_centers[cluster]

        norm = np.linalg.norm(centroid)

        assert norm > 0

        similarities = (

            embeddings[indices]

            @ (centroid / norm)

        )

        ranking = pool.iloc[
            indices
        ].copy()

        ranking["similarity"] = similarities

        ranking["word_count"] = (
            ranking["prompt_text"].str.split().str.len()
        )

        ranking["character_count"] = (
            ranking["prompt_text"].str.len()
        )

        ranking = ranking.sort_values(

            [
                "similarity",
                "word_count",
                "character_count",
                "candidate_id"
            ],

            ascending=[
                False, True, True, True
            ]

        )

        representatives.append(

            ranking.iloc[0]["candidate_id"]

        )

    return sorted(representatives)
