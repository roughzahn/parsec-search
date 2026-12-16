"""Deterministic fuzzy matching for explicit artist/title track requests."""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache


def normalize_text(value: str | None) -> str:
    if not isinstance(value, str):
        return ""
    folded = unicodedata.normalize("NFKD", value).casefold()
    without_marks = "".join(char for char in folded if not unicodedata.combining(char))
    return " ".join(re.findall(r"[^\W_]+", without_marks, flags=re.UNICODE))


def jaro_winkler_similarity(left: str, right: str, prefix_scale: float = 0.1) -> float:
    if left == right:
        return 1.0
    if not left or not right:
        return 0.0

    match_distance = max(len(left), len(right)) // 2 - 1
    match_distance = max(0, match_distance)
    left_matches = [False] * len(left)
    right_matches = [False] * len(right)
    matches = 0

    for left_index, char in enumerate(left):
        start = max(0, left_index - match_distance)
        end = min(left_index + match_distance + 1, len(right))
        for right_index in range(start, end):
            if right_matches[right_index] or char != right[right_index]:
                continue
            left_matches[left_index] = True
            right_matches[right_index] = True
            matches += 1
            break

    if matches == 0:
        return 0.0

    matched_left = [char for index, char in enumerate(left) if left_matches[index]]
    matched_right = [char for index, char in enumerate(right) if right_matches[index]]
    transpositions = sum(a != b for a, b in zip(matched_left, matched_right)) / 2.0
    jaro = (
        matches / len(left)
        + matches / len(right)
        + (matches - transpositions) / matches
    ) / 3.0

    prefix = 0
    for a, b in zip(left[:4], right[:4]):
        if a != b:
            break
        prefix += 1
    return min(1.0, jaro + prefix * prefix_scale * (1.0 - jaro))


def damerau_levenshtein_distance(left: str, right: str) -> int:
    """Unrestricted Damerau-Levenshtein distance (insert/delete/replace/transpose)."""
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)

    left_length = len(left)
    right_length = len(right)
    maximum = left_length + right_length
    matrix = [[0] * (right_length + 2) for _ in range(left_length + 2)]
    matrix[0][0] = maximum

    for i in range(left_length + 1):
        matrix[i + 1][0] = maximum
        matrix[i + 1][1] = i
    for j in range(right_length + 1):
        matrix[0][j + 1] = maximum
        matrix[1][j + 1] = j

    last_seen: dict[str, int] = {}
    for i in range(1, left_length + 1):
        last_match_column = 0
        for j in range(1, right_length + 1):
            previous_row = last_seen.get(right[j - 1], 0)
            previous_column = last_match_column
            cost = 1
            if left[i - 1] == right[j - 1]:
                cost = 0
                last_match_column = j

            matrix[i + 1][j + 1] = min(
                matrix[i][j] + cost,
                matrix[i + 1][j] + 1,
                matrix[i][j + 1] + 1,
                matrix[previous_row][previous_column]
                + (i - previous_row - 1) + 1 + (j - previous_column - 1),
            )
        last_seen[left[i - 1]] = i

    return matrix[left_length + 1][right_length + 1]


def damerau_levenshtein_similarity(left: str, right: str) -> float:
    if left == right:
        return 1.0
    longest = max(len(left), len(right))
    if longest == 0:
        return 1.0
    return max(0.0, 1.0 - damerau_levenshtein_distance(left, right) / longest)


@lru_cache(maxsize=100_000)
def _character_similarity(left: str, right: str) -> float:
    return (
        0.65 * jaro_winkler_similarity(left, right)
        + 0.35 * damerau_levenshtein_similarity(left, right)
    )


@lru_cache(maxsize=100_000)
def _token_similarity(left: str, right: str) -> float:
    left_tokens = set(left.split())
    right_tokens = set(right.split())
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def score_track_match(
    requested_artist: str,
    requested_title: str,
    candidate_artist: str,
    candidate_title: str,
    *,
    minimum_artist_score: float = 0.82,
    minimum_title_score: float = 0.82,
    minimum_total_score: float = 0.86,
) -> dict[str, float] | None:
    artist_query = normalize_text(requested_artist)
    title_query = normalize_text(requested_title)
    artist_candidate = normalize_text(candidate_artist)
    title_candidate = normalize_text(candidate_title)

    if not all((artist_query, title_query, artist_candidate, title_candidate)):
        return None

    if artist_query == artist_candidate:
        artist_score = 1.0
    elif min(len(artist_query), len(artist_candidate)) < 3:
        return None
    else:
        artist_score = _character_similarity(artist_query, artist_candidate)

    if title_query == title_candidate:
        title_score = 1.0
    elif min(len(title_query), len(title_candidate)) < 3:
        return None
    else:
        title_score = max(
            _character_similarity(title_query, title_candidate),
            _token_similarity(title_query, title_candidate),
        )
    total_score = 0.60 * artist_score + 0.40 * title_score

    if (artist_score < minimum_artist_score
            or title_score < minimum_title_score
            or total_score < minimum_total_score):
        return None

    return {
        "artistScore": round(artist_score, 6),
        "titleScore": round(title_score, 6),
        "score": round(total_score, 6),
    }
