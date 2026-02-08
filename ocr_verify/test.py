import pytesseract
import cv2
from pytesseract import Output
from .process_worker import (
    is_blurry, brightness_contrast, resize_image, 
    denoise, otsu_threshold, adaptive_threshold, auto_rotate
)

def run_ocr(img, config):
    data = pytesseract.image_to_data(
        img,
        output_type=Output.DICT,
        config=config
    )

    texts = []
    confidences = []

    for txt, conf in zip(data["text"], data["conf"]):
        if conf != "-1" and txt.strip():
            texts.append(txt)
            confidences.append(int(conf))

    avg_conf = sum(confidences) / len(confidences) if confidences else 0
    final_text = " ".join(texts)

    return final_text, avg_conf



def preprocess_conditionally(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    brightness, contrast = brightness_contrast(gray)

    # Always resize
    img = resize_image(img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # If low contrast or uneven lighting → adaptive threshold
    if contrast < 40 or brightness < 80 or brightness > 200:
        gray = denoise(gray)
        th = adaptive_threshold(gray)
        return th, "adaptive_threshold"

    # Default case
    gray = denoise(gray)
    th = otsu_threshold(gray)
    return th, "otsu_threshold"



def ocr_pipeline(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return {"status": "error", "reason": "Image not found"}

    # --- Quality gate ---
    blurry, blur_score = is_blurry(img)
    
    # --- Auto-rotate ---
    img, rotation_angle = auto_rotate(img)

    # --- Preprocess ---
    processed, method = preprocess_conditionally(img)

    # --- OCR attempt 1 ---
    config1 = "--oem 1 --psm 6"
    text1, conf1 = run_ocr(processed, config1)

    if conf1 >= 70:
        return {
            "status": "accepted",
            "text": text1,
            "confidence": conf1,
            "method": method,
            "attempt": 1
        }

    # --- Retry with stricter settings ---
    config2 = "--oem 1 --psm 7"
    text2, conf2 = run_ocr(processed, config2)

    if conf2 >= 70:
        return {
            "status": "accepted",
            "text": text2,
            "confidence": conf2,
            "method": method,
            "attempt": 2
        }

    # --- Return best attempt even if low confidence ---
    best_text = text1 if conf1 >= conf2 else text2
    best_conf = max(conf1, conf2)
    
    return {
        "status": "low_confidence",
        "text": best_text,
        "confidence": best_conf,
        "method": method,
        "reason": "Low OCR confidence"
    }



if __name__ == "__main__":
    result = ocr_pipeline("doc.jpg")

    if result["status"] == "accepted":
        print("OCR SUCCESS")
        print(result["text"])
        print("Confidence:", result["confidence"])
    else:
        print("OCR FAILED")
        print(result)
