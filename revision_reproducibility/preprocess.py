"""Original Arabic text preprocessing."""

import re
import unicodedata
import pandas as pd

INVISIBLE_PATTERN = re.compile(
    r"[\u200B\u200C\u200D\u200E\u200F"
    r"\u202A-\u202E\u2066-\u2069\uFEFF]"
)

ARABIC_DIACRITICS_PATTERN = re.compile(
    r"[\u0610-\u061A"
    r"\u064B-\u065F"
    r"\u0670"
    r"\u06D6-\u06ED]"
)

TATWEEL_PATTERN = re.compile(r"\u0640")

def prepare_prompt_text(value):
    """
    Conservative preprocessing for GPT input.

    Preserves:
    - Arabic dialect and spelling
    - punctuation
    - negation
    - repeated letters
    - Arabic and English words
    - numbers
    - sentiment expressions

    Changes only:
    - Unicode compatibility form
    - invisible formatting characters
    - repeated whitespace
    """

    if pd.isna(value):
        return ""

    text = unicodedata.normalize("NFKC", str(value))

    text = INVISIBLE_PATTERN.sub("", text)
    text = re.sub(r"[\r\n\t]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text

def prepare_keyword_text(value):
    """
    Arabic-normalized representation used only for keyword
    matching and keyword-frequency calculations.

    It is not used as the text shown to GPT.
    """

    text = prepare_prompt_text(value)

    # Lowercase English fragments
    text = text.lower()

    # Remove Arabic diacritics and Tatweel
    text = ARABIC_DIACRITICS_PATTERN.sub("", text)
    text = TATWEEL_PATTERN.sub("", text)

    # Normalize common Alef forms
    text = re.sub(r"[إأآٱ]", "ا", text)

    # Normalize Alef Maqsura
    text = text.replace("ى", "ي")

    # Replace punctuation and symbols with spaces.
    # Letters and numbers are retained.
    normalized_characters = []

    for character in text:
        unicode_category = unicodedata.category(character)

        if unicode_category.startswith(("P", "S")):
            normalized_characters.append(" ")
        else:
            normalized_characters.append(character)

    text = "".join(normalized_characters)

    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text

def prepare_semantic_text(value):
    """
    Light preprocessing for sentence embeddings.

    The embedding model will perform its own tokenization,
    so aggressive Arabic normalization is avoided.
    """

    return prepare_prompt_text(value)
