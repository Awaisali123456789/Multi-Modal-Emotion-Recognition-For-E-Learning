"""
text_module.py — Pollinations API call + fallback keyword classifier.

Runs in a background thread. Receives transcript strings from voice_module,
batches them, and sends to the Pollinations AI API for emotion classification.
Falls back to a local keyword-based classifier on API failure.
"""

import time
import json
import threading
import queue
import requests

from config import settings
from utils.logger import get_logger

logger = get_logger("text_module")

# ── Pollinations API config ─────────────────────────────────────────────────
API_URL = "https://text.pollinations.ai/openai"
API_MODEL = "openai-fast"

SYSTEM_PROMPT = (
    "You are an emotion classifier for an e-learning system. "
    "Classify the student's speech text into exactly ONE of these emotions: "
    "engaged, confused, bored, frustrated, neutral. "
    "Respond ONLY with a valid JSON object containing two fields: "
    '"emotion" (string) and "confidence" (float between 0.0 and 1.0). '
    "Example: {\"emotion\": \"confused\", \"confidence\": 0.82}"
)

# ── Keyword fallback classifier ─────────────────────────────────────────────
KEYWORD_RULES = {
    "confused": [
        "don't understand", "dont understand", "confused", "what do you mean",
        "what does that mean", "can you explain", "can you repeat", "lost",
        "not sure", "unclear", "huh", "what?",
    ],
    "frustrated": [
        "frustrated", "annoyed", "angry", "this is hard", "too difficult",
        "hate this", "impossible", "give up", "stuck", "can't do",
    ],
    "bored": [
        "bored", "boring", "not interesting", "whatever", "don't care",
        "too easy", "already know", "when will this end",
    ],
    "engaged": [
        "interesting", "cool", "awesome", "great", "love this",
        "makes sense", "got it", "understand", "wow", "amazing",
    ],
}


def _keyword_classify(text: str) -> tuple:
    """
    Fallback classifier — counts keyword hits per emotion category.
    Returns (emotion, confidence).
    """
    text_lower = text.lower()
    scores = {emo: 0 for emo in KEYWORD_RULES}

    for emo, keywords in KEYWORD_RULES.items():
        for kw in keywords:
            if kw in text_lower:
                scores[emo] += 1

    best_emo = max(scores, key=scores.get)
    if scores[best_emo] == 0:
        return "neutral", 0.40

    total_hits = sum(scores.values())
    confidence = min(scores[best_emo] / max(total_hits, 1), 1.0)
    return best_emo, round(confidence * 0.8, 2)  # cap confidence for fallback


def _call_pollinations(text: str, api_key: str) -> tuple:
    """
    Send text to Pollinations API for emotion classification.
    Returns (emotion, confidence) or raises on failure.
    """
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    payload = {
        "model": API_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
        "temperature": 0.2,
        "max_tokens": 60,
    }

    response = requests.post(API_URL, json=payload, headers=headers, timeout=15)
    response.raise_for_status()

    data = response.json()
    content = data["choices"][0]["message"]["content"].strip()

    # Parse JSON from response (handle markdown-wrapped JSON)
    if content.startswith("```"):
        content = content.split("```")[1]
        if content.startswith("json"):
            content = content[4:]
        content = content.strip()

    result = json.loads(content)
    emotion = result.get("emotion", "neutral").lower()
    confidence = float(result.get("confidence", 0.5))

    # Validate emotion is in our expected set
    valid_emotions = {"engaged", "confused", "bored", "frustrated", "neutral"}
    if emotion not in valid_emotions:
        emotion = "neutral"

    return emotion, round(confidence, 2)


def text_worker(
    transcript_queue: queue.Queue,
    result_queue: queue.Queue,
    stop_event: threading.Event,
):
    """
    Background worker — batches transcripts and classifies via Pollinations API.
    Falls back to keyword classifier on failure.
    """
    batch_interval = settings.get("text_batch_interval", 30)
    triggers = [t.lower() for t in settings.get("keyword_triggers", [])]
    api_key = settings.get("pollinations_api_key", "")

    if not api_key:
        logger.warning("No Pollinations API key — will use keyword classifier only.")

    logger.info("Text module started (batch interval=%ds)", batch_interval)

    buffer = []           # list of {"text": str, "timestamp": float}
    last_flush = time.time()

    try:
        while not stop_event.is_set():
            # Drain transcript queue
            try:
                while True:
                    item = transcript_queue.get_nowait()
                    buffer.append(item)
            except queue.Empty:
                pass

            now = time.time()

            # Check for keyword triggers in recent additions
            trigger_found = False
            for item in buffer:
                text_lower = item["text"].lower()
                for trigger in triggers:
                    if trigger in text_lower:
                        trigger_found = True
                        break
                if trigger_found:
                    break

            # Flush if trigger found or batch interval elapsed
            should_flush = (
                len(buffer) > 0
                and (trigger_found or (now - last_flush) >= batch_interval)
            )

            if should_flush:
                combined_text = " ".join(item["text"] for item in buffer)
                timestamp = buffer[-1]["timestamp"]
                buffer.clear()
                last_flush = now

                emotion, confidence = "neutral", 0.40

                # Try Pollinations API
                if api_key:
                    try:
                        emotion, confidence = _call_pollinations(combined_text, api_key)
                        logger.debug("Pollinations → %s (%.0f%%)", emotion, confidence * 100)
                    except Exception as e:
                        logger.warning("Pollinations API failed: %s — using keyword fallback", e)
                        emotion, confidence = _keyword_classify(combined_text)
                else:
                    emotion, confidence = _keyword_classify(combined_text)

                payload = {
                    "emotion": emotion,
                    "confidence": confidence,
                    "text_snippet": combined_text[:100],
                    "timestamp": timestamp,
                }

                if result_queue.full():
                    try: result_queue.get_nowait()
                    except queue.Empty: pass
                result_queue.put(payload)

            time.sleep(1)  # check every second

    finally:
        logger.info("Text module stopped.")
