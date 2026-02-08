import os
import json
import subprocess
import cv2
from ocr_verify.test import ocr_pipeline, run_ocr
from ocr_verify.process_worker import is_blurry
from ocr_verify.logic_worker import decide_document_action
import pytesseract
from pytesseract import Output

def classify_document_ml(text):
    """Calls the Java Smile ML service."""
    base_dir = "ml-model/smile-demo"
    input_path = os.path.join(base_dir, "input.json")
    output_path = os.path.join(base_dir, "output.json")

    # 1. Prepare input JSON
    input_data = {"text": text}
    with open(input_path, "w") as f:
        json.dump(input_data, f)

    # 2. Call Java CLI
    command = [
        "mvn", "exec:java", 
        "-Dexec.mainClass=com.example.cli.ClassifierCLI", 
        "-Dexec.args=input.json output.json"
    ]
    
    result = subprocess.run(command, capture_output=True, text=True, cwd=base_dir)
    
    if result.returncode != 0:
        print(f"ML Error: {result.stderr}")
        return "UNKNOWN"

    # 3. Read output JSON
    if os.path.exists(output_path):
        with open(output_path, "r") as f:
            output_data = json.load(f)
            return output_data.get("documentType", "UNKNOWN")
    return "UNKNOWN"

def run_full_pipeline(image_path):
    print(f"\n--- Processing: {os.path.basename(image_path)} ---")
    
    # 1. Image checks (Blur etc)
    img = cv2.imread(image_path)
    if img is None:
        return {"error": "Image not found"}
    
    blurry, blur_score = is_blurry(img)
    
    # 2. OCR Pipeline
    ocr_result = ocr_pipeline(image_path)
    
    if ocr_result["status"] == "error":
        return {
            "image": image_path,
            "decision": "REJECT",
            "reason": ocr_result.get("reason", "OCR_ERROR")
        }

    extracted_text = ocr_result.get("text", "")
    avg_confidence = ocr_result.get("confidence", 0)
    
    if not extracted_text:
        return {
            "image": image_path,
            "decision": "REJECT",
            "reason": "NO_TEXT_EXTRACTED",
            "blur_score": blur_score
        }
    
    # Get word confidences for logic-worker (re-run run_ocr to get details if needed, 
    # but let's assume we can get them from the pipeline or simple re-run)
    # For now, let's simulate word confidences or add them to test.py
    # Re-running run_ocr for full metadata:
    processed_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) # Simplified for metadata
    data = pytesseract.image_to_data(processed_img, output_type=Output.DICT)
    word_confidences = [int(conf) for conf in data["conf"] if conf != "-1"]

    # 3. ML Classification
    ml_prediction = classify_document_ml(extracted_text)
    print(f"ML Predicted: {ml_prediction}")

    # 4. Logic/Verification Decision
    ocr_metadata = {
        "confidence": avg_confidence,
        "image_blur_score": blur_score,
        "text_length": len(extracted_text),
        "word_confidences": word_confidences
    }
    
    final_decision = decide_document_action(ocr_metadata, ml_prediction)
    
    return {
        "image": image_path,
        "ocr_text_snippet": (extracted_text[:50] + "...") if len(extracted_text) > 50 else extracted_text,
        "ml_result": ml_prediction,
        "verification": final_decision
    }

def check_model_exists():
    model_path = "ml-model/smile-demo/document.model"
    if not os.path.exists(model_path):
        print("ML Model not found. Training it now...")
        # First ensure training data is there (simplified, assuming dataset_generator.py was run)
        if not os.path.exists("training_data.csv"):
            print("Running dataset generator...")
            subprocess.run(["python3", "dataset_generator.py"], cwd="ml-model")
        
        subprocess.run(["mvn", "exec:java", "-Dexec.mainClass=com.example.ml.OfflineTrainer"], cwd="ml-model/smile-demo")
        print("Model trained.")

if __name__ == "__main__":
    check_model_exists()
    
    target_dir = "ocr_verify"
    images = [f for f in os.listdir(target_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    # Sort for consistent output
    images.sort()
    
    # Process first 5 images for the demo
    results = []
    print(f"Starting batch process for {len(images[:5])} images in {target_dir}...")
    
    for img_name in images[:5]:
        img_path = os.path.join(target_dir, img_name)
        res = run_full_pipeline(img_path)
        results.append(res)
        
    print("\n\n" + "="*80)
    print(f"{'FILE':35} | {'ML':10} | {'DECISION':20} | {'REASON/FLAGS'}")
    print("="*80)
    for res in results:
        img_name = os.path.basename(res["image"])
        ml_type = res.get("ml_result", "N/A")
        
        if "error" in res:
            decision = "ERROR"
            reason = res["error"]
        elif "verification" in res:
            decision = res["verification"]["decision"]
            reason = res["verification"].get("reason") or str(res["verification"].get("flags", []))
        else:
            decision = res.get("decision", "UNKNOWN")
            reason = res.get("reason", "N/A")
            
        print(f"{img_name:35} | {ml_type:10} | {decision:20} | {reason}")
    print("="*80)
