"""
emotion_mapper.py — Maps raw DeepFace emotion labels to simplified e-learning labels.

DeepFace outputs:  happy, sad, angry, surprise, fear, disgust, neutral
E-learning labels: engaged, confused, bored, frustrated, neutral
"""

# Mapping from DeepFace emotion → e-learning emotion
DEEPFACE_TO_ELEARNING = {
    "happy": "engaged",
    "surprise": "engaged",
    "neutral": "neutral",
    "sad": "bored",
    "fear": "confused",
    "disgust": "frustrated",
    "angry": "frustrated",
}

# Canonical set of e-learning emotions used everywhere in the system
ELEARNING_EMOTIONS = ["engaged", "confused", "bored", "frustrated", "neutral"]

# Emoji indicators for each emotion
EMOTION_EMOJI = {
    "engaged": "😊",
    "confused": "😕",
    "bored": "😴",
    "frustrated": "😤",
    "neutral": "😐",
    "sleepy": "💤",
    "away": "👋",
}


def map_deepface_emotion(deepface_emotion: str) -> str:
    """Convert a DeepFace emotion string to an e-learning label."""
    return DEEPFACE_TO_ELEARNING.get(deepface_emotion.lower(), "neutral")


def map_deepface_scores(emotion_scores: dict) -> dict:
    """
    Aggregate DeepFace per-emotion scores into e-learning label scores.
    
    Args:
        emotion_scores: dict like {"happy": 45.2, "sad": 10.1, ...} from DeepFace
    
    Returns:
        dict like {"engaged": 55.3, "bored": 10.1, ...} summed by mapping
    """
    elearning_scores = {e: 0.0 for e in ELEARNING_EMOTIONS}
    for df_emotion, score in emotion_scores.items():
        el_emotion = map_deepface_emotion(df_emotion)
        elearning_scores[el_emotion] += score
    return elearning_scores
