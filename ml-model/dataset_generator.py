import os
import csv
import re
import pytesseract
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

# Mapping folder names to DocumentType ordinal values
LABEL_MAP = {
    "PAN": 0,
    "pan_back": 0,
    "AADHAAR": 1,
    "aadhar_back": 1,
    "driving license front": 2,
    "driving license back": 2,
    "PASSPORT": 3,
    "passport_back": 3
}

def auto_rotate(img):
    try:
        # Tesseract OSD works better on RGB images
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        osd = pytesseract.image_to_osd(img_rgb)
        rotate = int(re.search(r'Rotate: (\d+)', osd).group(1))
        
        if rotate == 90:
            return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        elif rotate == 180:
            return cv2.rotate(img, cv2.ROTATE_180)
        elif rotate == 270:
            return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    except Exception:
        pass
    return img

def extract_features(text):
    text_clean = text.replace('\n', ' ')
    digits = re.sub(r'\D', '', text_clean)
    digit_count = len(digits)
    
    has_aadhaar_pattern = 1 if re.search(r'\d{12}', digits) else 0
    has_pan_pattern = 1 if re.search(r'[A-Z]{5}[0-9]{4}[A-Z]', text_clean) else 0
    
    text_lower = text_clean.lower()
    has_govt = 1 if "government" in text_lower or "india" in text_lower else 0
    has_india = 1 if "india" in text_lower else 0
    has_license = 1 if "driving" in text_lower or "licence" in text_lower else 0
    has_passport = 1 if "passport" in text_lower else 0
    
    return [digit_count, has_aadhaar_pattern, has_pan_pattern, has_govt, has_india, has_license, has_passport]

def main():
    dataset = []
    base_path = "."
    
    print("Starting HEALTHY feature extraction from images...")
    
    all_folders = [d for d in os.listdir(base_path) if os.path.isdir(d)]
    folders_to_process = [f for f in all_folders if f in LABEL_MAP]
    
    for folder in folders_to_process:
        label = LABEL_MAP[folder]
        folder_path = os.path.join(base_path, folder)
        
        print(f"Processing folder: {folder}")
        files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        # Taking more samples but with quality filter
        subset_limit = 50 
        processed_count = 0
        
        for filename in tqdm(files, desc=f"Images in {folder}"):
            if processed_count >= subset_limit:
                break
                
            file_path = os.path.join(folder_path, filename)
            try:
                img = cv2.imread(file_path)
                if img is None: continue
                
                # 1. Rotate
                img = auto_rotate(img)
                
                # 2. OCR
                text = pytesseract.image_to_string(img)
                
                # 3. Features
                features = extract_features(text)
                
                # QUALITY FILTER: If everything except digitCount is 0, skip
                # Actually, if even digitCount is 0, definitely skip.
                if sum(features) == 0:
                    continue
                
                features.append(label)
                dataset.append(features)
                processed_count += 1
                
            except Exception:
                continue

    # Save to CSV
    output_file = "training_data.csv"
    with open(output_file, "w", newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["digitCount", "hasAadhaarPattern", "hasPanPattern", "hasGovt", "hasIndia", "hasLicense", "hasPassport", "label"])
        writer.writerows(dataset)
    
    print(f"\nDataset generation complete! Saved to {output_file}")
    print(f"Total healthy samples: {len(dataset)}")

if __name__ == "__main__":
    main()
