"""
nlp_models.py — Module xử lý NLP cho MyTravelHelper.

Dùng 3 model Hugging Face miễn phí, chạy local trên CPU bằng thư viện transformers:
  * SENTIMENT_MODEL : phân tích cảm xúc (positive / neutral / negative), đa ngôn ngữ
  * ZEROSHOT_MODEL  : zero-shot classification, dùng chung cho aspect, intent và topic
  * NER_MODEL       : nhận dạng thực thể (PER, LOC, ORG, MISC)

Model được tải về cache của Hugging Face (~/.cache/huggingface) ở lần chạy đầu tiên.
"""

from __future__ import annotations

import re
from typing import Dict, List

from transformers import pipeline

# ---------------------------------------------------------------------------
# Cấu hình model
# ---------------------------------------------------------------------------
SENTIMENT_MODEL = "lxyuan/distilbert-base-multilingual-cased-sentiments-student"
ZEROSHOT_MODEL = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
NER_MODEL = "dslim/bert-base-NER"

MODEL_INFO = [
    {
        "key": "sentiment",
        "model": SENTIMENT_MODEL,
        "task": "text-classification",
        "languages": "Đa ngôn ngữ (en, es, fr, de, ja, zh, id, ms, ar, ...)",
        "size": "~540 MB",
        "reason": "Nhỏ (DistilBERT), chạy nhanh trên CPU, có 3 nhãn pos/neu/neg.",
    },
    {
        "key": "zeroshot",
        "model": ZEROSHOT_MODEL,
        "task": "zero-shot-classification",
        "languages": "~100 ngôn ngữ (có tiếng Việt)",
        "size": "~560 MB",
        "reason": "Một model dùng cho 3 việc (aspect, intent, topic), không cần huấn luyện, đổi nhãn tùy ý.",
    },
    {
        "key": "ner",
        "model": NER_MODEL,
        "task": "token-classification (NER)",
        "languages": "Tiếng Anh",
        "size": "~430 MB",
        "reason": "Model NER phổ biến, chính xác cao với địa danh (LOC), tổ chức (ORG), người (PER).",
    },
]

# ---------------------------------------------------------------------------
# Nhãn dùng cho zero-shot
# ---------------------------------------------------------------------------
ASPECTS = ["price", "service", "room", "food", "location", "cleanliness"]

INTENTS = [
    "book a hotel",
    "find a flight",
    "recommend tourist attractions",
    "find a restaurant",
    "check the weather",
    "plan a travel itinerary",
    "rent a car or transportation",
]

TOPICS = [
    "accommodation",
    "transportation",
    "food and dining",
    "sightseeing and attractions",
    "staff and service",
    "price and value",
    "weather",
    "cleanliness",
]

# Template giả thuyết cho zero-shot (giúp model hiểu ngữ cảnh tốt hơn)
ASPECT_TEMPLATE = "This sentence is about {}."
INTENT_TEMPLATE = "The user wants to {}."
TOPIC_TEMPLATE = "This review talks about {}."


# ---------------------------------------------------------------------------
# Tải model
# ---------------------------------------------------------------------------
def load_models(use_ner: bool = True) -> Dict[str, object]:
    """Tải các pipeline. device=-1 nghĩa là chạy trên CPU."""
    models = {
        "sentiment": pipeline("text-classification", model=SENTIMENT_MODEL, device=-1),
        "zeroshot": pipeline("zero-shot-classification", model=ZEROSHOT_MODEL, device=-1),
    }
    if use_ner:
        models["ner"] = pipeline(
            "token-classification",
            model=NER_MODEL,
            aggregation_strategy="simple",
            device=-1,
        )
    return models


# ---------------------------------------------------------------------------
# Tiện ích
# ---------------------------------------------------------------------------
def split_sentences(text: str) -> List[str]:
    """Tách văn bản thành các câu/mệnh đề. Tách thêm ở 'but'/'nhưng' để aspect rõ hơn."""
    parts = re.split(r"[.!?;\n]+|\bbut\b|\bhowever\b|\bnhưng\b|\btuy nhiên\b", text, flags=re.I)
    return [p.strip(" ,") for p in parts if p and len(p.strip(" ,")) > 2]


def _normalize_sentiment_label(label: str) -> str:
    label = label.lower()
    if "pos" in label:
        return "positive"
    if "neg" in label:
        return "negative"
    return "neutral"


# ---------------------------------------------------------------------------
# 1. Cảm xúc tổng thể
# ---------------------------------------------------------------------------
def overall_sentiment(models, text: str) -> Dict:
    out = models["sentiment"](text, truncation=True, max_length=512)[0]
    return {"label": _normalize_sentiment_label(out["label"]), "score": round(float(out["score"]), 3)}


# ---------------------------------------------------------------------------
# 2. Cảm xúc theo khía cạnh (aspect-based sentiment)
# ---------------------------------------------------------------------------
def aspect_sentiment(models, review: str, aspects: List[str] = None, threshold: float = 0.5) -> List[Dict]:
    """
    Pipeline: tách câu -> zero-shot gán aspect cho từng câu -> phân tích cảm xúc câu đó.
    Mỗi câu có thể thuộc nhiều aspect (multi_label=True).
    """
    aspects = aspects or ASPECTS
    results = []
    for sent in split_sentences(review):
        z = models["zeroshot"](sent, aspects, multi_label=True, hypothesis_template=ASPECT_TEMPLATE)
        found = [(l, s) for l, s in zip(z["labels"], z["scores"]) if s >= threshold]
        if not found:
            continue
        senti = overall_sentiment(models, sent)
        for aspect, a_score in found:
            results.append(
                {
                    "aspect": aspect,
                    "sentence": sent,
                    "sentiment": senti["label"],
                    "sentiment_score": senti["score"],
                    "aspect_score": round(float(a_score), 3),
                }
            )
    return results


def summarize_aspects(aspect_rows: List[Dict]) -> List[Dict]:
    """Gộp kết quả theo aspect: đếm số câu positive/neutral/negative."""
    summary: Dict[str, Dict[str, int]] = {}
    for r in aspect_rows:
        s = summary.setdefault(r["aspect"], {"positive": 0, "neutral": 0, "negative": 0})
        s[r["sentiment"]] += 1
    rows = []
    for aspect, c in summary.items():
        verdict = max(c, key=c.get)
        rows.append({"aspect": aspect, **c, "overall": verdict})
    return rows


# ---------------------------------------------------------------------------
# 3. Phân loại ý định (intent) + trích xuất thực thể (entity)
# ---------------------------------------------------------------------------
def classify_intent(models, request: str, intents: List[str] = None) -> Dict:
    intents = intents or INTENTS
    z = models["zeroshot"](request, intents, hypothesis_template=INTENT_TEMPLATE)
    return {
        "intent": z["labels"][0],
        "score": round(float(z["scores"][0]), 3),
        "all": {l: round(float(s), 3) for l, s in zip(z["labels"], z["scores"])},
    }


_DATE_PATTERNS = [
    r"\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b",
    r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{1,2}(?:st|nd|rd|th)?\b",
    r"\b\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\b",
    r"\b(?:today|tomorrow|tonight|next week|this weekend|next month)\b",
    r"\bngày\s+\d{1,2}(?:\s*(?:/|tháng)\s*\d{1,2})?\b",
]
_MONEY_PATTERNS = [
    r"[$€£]\s?\d[\d,.]*",
    r"\b\d[\d,.]*\s?(?:usd|vnd|eur|dollars?|đồng|đ|k|triệu)\b",
]
_DURATION_PATTERNS = [r"\b\d+\s?(?:days?|nights?|weeks?|ngày|đêm|tuần)\b"]
_PEOPLE_PATTERNS = [r"\b\d+\s?(?:people|persons?|adults?|kids?|children|guests?|người)\b"]


def _regex_entities(text: str) -> List[Dict]:
    ents = []
    for etype, patterns in [
        ("DATE", _DATE_PATTERNS),
        ("MONEY", _MONEY_PATTERNS),
        ("DURATION", _DURATION_PATTERNS),
        ("PEOPLE_COUNT", _PEOPLE_PATTERNS),
    ]:
        for p in patterns:
            for m in re.finditer(p, text, flags=re.I):
                ents.append({"text": m.group().strip(), "type": etype, "score": 1.0, "source": "regex"})
    return ents


def extract_entities(models, request: str) -> List[Dict]:
    """Kết hợp NER (địa danh, tổ chức, người) với regex (ngày, tiền, số đêm, số người)."""
    ents = []
    if "ner" in models:
        for e in models["ner"](request):
            ents.append(
                {
                    "text": e["word"],
                    "type": e["entity_group"],
                    "score": round(float(e["score"]), 3),
                    "source": "ner",
                }
            )
    ents.extend(_regex_entities(request))
    # Bỏ trùng lặp
    seen, unique = set(), []
    for e in ents:
        key = (e["text"].lower(), e["type"])
        if key not in seen:
            seen.add(key)
            unique.append(e)
    return unique


def analyze_request(models, request: str) -> Dict:
    return {"intent": classify_intent(models, request), "entities": extract_entities(models, request)}


# ---------------------------------------------------------------------------
# 4. Phát hiện chủ đề (topic detection)
# ---------------------------------------------------------------------------
def detect_topics(models, review: str, topics: List[str] = None, threshold: float = 0.5) -> List[Dict]:
    topics = topics or TOPICS
    z = models["zeroshot"](review, topics, multi_label=True, hypothesis_template=TOPIC_TEMPLATE)
    return [
        {"topic": l, "score": round(float(s), 3)}
        for l, s in zip(z["labels"], z["scores"])
        if s >= threshold
    ]


# ---------------------------------------------------------------------------
# Phân tích review đầy đủ
# ---------------------------------------------------------------------------
def analyze_review(models, review: str, threshold: float = 0.5) -> Dict:
    aspects = aspect_sentiment(models, review, threshold=threshold)
    return {
        "overall": overall_sentiment(models, review),
        "aspects": aspects,
        "aspect_summary": summarize_aspects(aspects),
        "topics": detect_topics(models, review, threshold=threshold),
    }
