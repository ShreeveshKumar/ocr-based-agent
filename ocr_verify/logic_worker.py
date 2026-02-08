def is_low_confidence(confidence):
    return confidence < 60


def is_borderline_confidence(confidence):
    return 60 <= confidence < 80


def is_image_blurry(blur_score):
    return blur_score < 120


def is_text_incomplete(text_length):
    return text_length < 25


def has_many_uncertain_words(word_confidences):
    low_conf_words = [c for c in word_confidences if c < 50]
    return len(low_conf_words) > 3



def decide_document_action(ocr, ml_result):
    """
    ocr: dict containing confidence, image_blur_score, text_length, word_confidences, has_required_keywords
    ml_result: str (document type like 'AADHAAR', 'PAN', etc.)
    """
    
    # Critical rejection: Pure confidence
    if is_low_confidence(ocr.get("confidence", 0)):
        return {
            "decision": "REJECT",
            "reason": "OCR_CONFIDENCE_TOO_LOW",
            "ml_prediction": ml_result
        }

    # Decision logic
    manual_flags = []

    if is_borderline_confidence(ocr.get("confidence", 0)):
        manual_flags.append("BORDERLINE_CONFIDENCE")

    if is_image_blurry(ocr.get("image_blur_score", 0)):
        manual_flags.append("IMAGE_NOT_CLEAR")

    if is_text_incomplete(ocr.get("text_length", 0)):
        manual_flags.append("TEXT_INCOMPLETE")

    if has_many_uncertain_words(ocr.get("word_confidences", [])):
        manual_flags.append("UNCERTAIN_TEXT")

    # ML Specific Validation: If ML says UNKNOWN, flag it
    if ml_result == "UNKNOWN":
        manual_flags.append("DOCUMENT_TYPE_UNKNOWN")

    if manual_flags:
        return {
            "decision": "MANUAL_VERIFICATION",
            "flags": manual_flags,
            "ml_prediction": ml_result
        }

    return {
        "decision": "VALID",
        "reason": "PASSED_ALL_RULES",
        "ml_prediction": ml_result
    }
