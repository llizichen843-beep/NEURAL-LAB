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
