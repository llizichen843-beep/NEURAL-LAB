import re


def normalize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text.lower())


def token_precision_recall_f1(prediction: str, reference: str) -> dict[str, float]:
    pred = normalize(prediction)
    ref = normalize(reference)
    if not pred and not ref:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not pred or not ref:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    from collections import Counter
    pred_count, ref_count = Counter(pred), Counter(ref)
    overlap = sum((pred_count & ref_count).values())
    precision = overlap / len(pred)
    recall = overlap / len(ref)
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def exact_match(prediction: str, reference: str) -> float:
    """1.0 when normalized token sequences are identical, else 0.0."""
    return 1.0 if normalize(prediction) == normalize(reference) else 0.0


def recall_at_k(retrieved: list[str], expected: list[str], k: int) -> float:
    """Fraction of expected titles present in the first k retrieved titles.

    Duplicate retrieved titles (multiple chunks of one document) count once.
    An empty expected set is vacuously fully recalled.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k 必须大于等于 1")
    expected_set = set(expected)
    if not expected_set:
        return 1.0
    seen: list[str] = []
    for title in retrieved:
        if title not in seen:
            seen.append(title)
    hits = expected_set & set(seen[:k])
    return round(len(hits) / len(expected_set), 4)


def reciprocal_rank(retrieved: list[str], expected: list[str]) -> float:
    """1/rank of the first expected title in retrieved order, else 0.0."""
    expected_set = set(expected)
    seen: list[str] = []
    for title in retrieved:
        if title not in seen:
            seen.append(title)
    for index, title in enumerate(seen, start=1):
        if title in expected_set:
            return round(1.0 / index, 4)
    return 0.0


def aggregate(rows: list[dict[str, float]]) -> dict[str, float]:
    """Macro-average each metric across rows; empty input averages to {}."""
    if not rows:
        return {}
    keys = sorted({key for row in rows for key in row})
    return {
        key: round(sum(row.get(key, 0.0) for row in rows) / len(rows), 4)
        for key in keys
    }
