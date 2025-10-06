import cv2
import numpy as np

def preprocess_page(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                   cv2.THRESH_BINARY_INV, 15, 8)
    return thresh

def extract_answer_regions(bin_img):
    contours, _ = cv2.findContours(bin_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    qid = 1
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w > 100 and h > 20:  # ignore noise
            boxes.append({"qid": f"Q{qid}", "bbox": (x, y, w, h)})
            qid += 1
    boxes.sort(key=lambda b: b["bbox"][1])  # top-to-bottom order
    return boxes
