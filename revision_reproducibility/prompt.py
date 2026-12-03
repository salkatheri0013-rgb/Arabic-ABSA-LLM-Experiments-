"""Reconstruct the experimental Arabic ABSA prompts.

Input demonstrations must be supplied in their recorded order.
Each demonstration contains prompt_text and six aspect labels.
The target input contains review text only.
No evaluation annotations are required.
"""

import json
from pathlib import Path

ASPECTS = [
    "الخدمة",
    "الطعام",
    "الغرفة",
    "المرافق",
    "المناطق العامة",
    "الموقع"
]


def demonstration_answer_json(row):

    answer = {
        aspect: int(row[aspect])
        for aspect in ASPECTS
    }

    assert all(
        value in (0, 1, 2, 3)
        for value in answer.values()
    )

    return json.dumps(
        answer,
        ensure_ascii=False,
        separators=(",", ":")
    )


def build_prompt(demonstrations, target_review_text):

    demonstrations = list(demonstrations)

    assert len(demonstrations) in (0, 5)

    candidate_ids = [
        row["candidate_id"]
        for row in demonstrations
    ]

    assert len(set(candidate_ids)) == len(candidate_ids)

    target_review_text = str(target_review_text).strip()

    assert target_review_text

    target_block = "\n".join([
        "[المراجعة المطلوب تصنيفها]",
        "<review>",
        target_review_text,
        "</review>",
        "أعد التصنيف المطلوب فقط."
    ])

    if not demonstrations:
        return target_block

    prompt_parts = [
        "فيما يلي خمسة أمثلة توضح أسلوب الترميز المطلوب."
    ]

    for number, row in enumerate(demonstrations, start=1):

        review_text = str(row["prompt_text"]).strip()

        assert review_text

        prompt_parts.append(
            "\n".join([
                f"[مثال {number}]",
                "<review>",
                review_text,
                "</review>",
                "التصنيف الصحيح:",
                demonstration_answer_json(row)
            ])
        )

    prompt_parts.append(target_block)

    return "\n\n".join(prompt_parts)


def load_configuration(path=None):

    if path is None:

        path = Path(__file__).with_name(
            "prompt_config.json"
        )

    with Path(path).open("r", encoding="utf-8") as f:

        return json.load(f)


def build_request(
    custom_id,
    demonstrations,
    target_review_text,
    configuration
):

    body = dict(configuration)

    body["input"] = build_prompt(
        demonstrations,
        target_review_text
    )

    return {
        "custom_id": custom_id,
        "method": "POST",
        "url": "/v1/responses",
        "body": body
    }
