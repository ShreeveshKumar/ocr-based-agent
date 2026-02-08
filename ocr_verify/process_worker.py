import cv2
import pytesseract
import re

def is_blurry(img, threshold=100):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    variance = cv2.Laplacian(gray, cv2.CV_64F).var()
    return variance < threshold, variance

def brightness_contrast(gray):
    brightness = gray.mean()
    contrast = gray.std()
    return brightness, contrast

def resize_image(img, scale=2):
    return cv2.resize(
        img, None,
        fx=scale, fy=scale,
        interpolation=cv2.INTER_CUBIC
    )

def denoise(gray):
    return cv2.bilateralFilter(gray, 9, 75, 75)


def otsu_threshold(gray):
    return cv2.threshold(
        gray, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )[1]


def auto_rotate(img):
    try:
        osd = pytesseract.image_to_osd(img)
        rotate = int(re.search(r'Rotate: (\d+)', osd).group(1))
        
        if rotate == 90:
            return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), 90
        elif rotate == 180:
            return cv2.rotate(img, cv2.ROTATE_180), 180
        elif rotate == 270:
            return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE), 270
    except Exception:
        pass
    return img, 0


def adaptive_threshold(gray):
    return cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31, 2
    )
