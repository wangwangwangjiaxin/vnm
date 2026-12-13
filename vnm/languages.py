from __future__ import annotations

LANGUAGE_NAMES = {
    "bn": "Bengali",
    "hi": "Hindi",
    "ml": "Malayalam",
    "ha": "Hausa",
    "kr": "Kanuri",
    "ti": "Tigrinya",
    "uy": "Uyghur",
    "de": "German",
    "fr": "French",
    "cs": "Czech",
}

ALIASES = {"ma": "ml", "uk": "uy"}


def normalize_lang(lang: str) -> str:
    code = ALIASES.get(lang.strip().lower(), lang.strip().lower())
    if code not in LANGUAGE_NAMES:
        raise ValueError(f"Unsupported language code: {lang!r}")
    return code


def language_name(lang: str) -> str:
    return LANGUAGE_NAMES[normalize_lang(lang)]
