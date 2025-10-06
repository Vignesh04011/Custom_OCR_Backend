#!/usr/bin/env python3
"""
src/main.py — Full OCR pipeline for handwritten answer sheets.
"""

import os
import json
import argparse
import numpy as np
from glob import glob
from tqdm import tqdm
import cv2
import torch
from pdf2image import convert_from_path

from src.recognition.crnn_model import CRNN
from src.recognition.decoder_with_lm import beam_search_decode
from src.utils.preprocess import preprocess_page, extract_answer_regions

# --------------------------
# Helper to load vocab
# --------------------------
def load_vocab(vocab_path):
    """
    Load character vocabulary from vocab.txt.
    Returns:
        char2idx: dict {char: index}
        idx2char: dict {index: char}
    """
    char2idx = {}
    idx2char = {}
    with open(vocab_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f.readlines()):
            char = line.strip()
            char2idx[char] = idx
            idx2char[idx] = char
    return char2idx, idx2char

# --------------------------
# Load CRNN model
# --------------------------
def load_model(checkpoint, vocab, device):
    char2idx, idx2char = load_vocab(vocab)
    idx2char = [idx2char[i] for i in sorted(idx2char.keys())]
    model = CRNN(nclass=len(char2idx)).to(device)
    checkpoint_data = torch.load(checkpoint, map_location=device)
    model.load_state_dict(checkpoint_data["model_state"])
    model.eval()
    print(f"✅ Model loaded from {checkpoint}")
    return model, char2idx, idx2char

# --------------------------
# Recognize single image
# --------------------------
def recognize_image(model, img, idx2char, lm_path, device):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = img.shape
    if h != 32:
        img = cv2.resize(img, (int(w * (32 / h)), 32))
    img = (img.astype("float32") / 255.0 - 0.5) / 0.5
    tensor = torch.tensor(img).unsqueeze(0).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        pred = beam_search_decode(logits, idx2char, lm_path)

    if isinstance(pred, list):
        pred = pred[0]  # take top prediction if list
    return pred.strip()

# --------------------------
# Process one page
# --------------------------
def process_page(img, model, idx2char, lm_path, device):
    preproc = preprocess_page(img)
    regions = extract_answer_regions(preproc)
    results = []

    for region in tqdm(regions, desc="🔹 OCR on page"):
        x, y, w, h = region["bbox"]
        cropped = img[y:y+h, x:x+w]
        text = recognize_image(model, cropped, idx2char, lm_path, device)
        results.append({"question_id": region["qid"], "answer": text})
    return results

# --------------------------
# Process PDF or folder
# --------------------------
def process_input(input_path):
    if os.path.isdir(input_path):
        image_paths = sorted(glob(os.path.join(input_path, "*.jpg")) +
                             glob(os.path.join(input_path, "*.png")))
        pages = [cv2.imread(p) for p in image_paths]
    elif input_path.lower().endswith(".pdf"):
        pages = [cv2.cvtColor(np.array(p), cv2.COLOR_RGB2BGR)
                 for p in convert_from_path(
                     input_path,
                     poppler_path=r"C:\Program Files\poppler-25.07.0\Library\bin"
                 )]
    else:
        raise ValueError("Input must be a folder of images or a PDF file.")
    return pages

# --------------------------
# Merge multipage answers
# --------------------------
def merge_across_pages(all_results):
    merged = {}
    for page_results in all_results:
        for item in page_results:
            qid = item["question_id"]
            if qid not in merged:
                merged[qid] = item["answer"]
            else:
                merged[qid] += " " + item["answer"]
    return merged

# --------------------------
# Main CLI
# --------------------------
def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, char2idx, idx2char = load_model(args.checkpoint, args.vocab, device)

    pages = process_input(args.input)
    print(f"📄 Loaded {len(pages)} page(s)")

    all_results = []
    for i, page in enumerate(pages, 1):
        print(f"\n===== Processing Page {i}/{len(pages)} =====")
        page_results = process_page(page, model, idx2char, args.lm, device)
        all_results.append(page_results)

    final_answers = merge_across_pages(all_results)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(final_answers, f, indent=2, ensure_ascii=False)

    print(f"\n✅ OCR completed! Results saved to {args.output}")

# --------------------------
# CLI entry
# --------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to PDF or image folder")
    parser.add_argument("--checkpoint", required=True, help="Path to CRNN checkpoint (.pt)")
    parser.add_argument("--vocab", required=True, help="Path to vocab.txt")
    parser.add_argument("--lm", required=True, help="Path to char LM JSON")
    parser.add_argument("--output", default="results/output.json", help="Output JSON path")
    args = parser.parse_args()
    main(args)
