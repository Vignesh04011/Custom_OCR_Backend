from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
import shutil, os
from src.main import process_input, process_page, merge_across_pages, load_model
import torch

# --------------------------
# FastAPI instance
# --------------------------
app = FastAPI()

# --------------------------
# Device
# --------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

# --------------------------
# Load CRNN model at startup
# --------------------------
model, char2idx, idx2char = load_model(
    "models/crnn_epoch037.pt", 
    "src/recognition/vocab.txt", 
    device
)
lm_path = "models/char_lm.json"

# --------------------------
# Upload folder
# --------------------------
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# --------------------------
# Upload endpoint
# --------------------------
@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    # Save uploaded PDF
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Run OCR
    pages = process_input(file_path)
    all_results = []
    for page in pages:
        page_results = process_page(page, model, idx2char, lm_path, device)
        all_results.append(page_results)

    # Merge answers across pages
    final_answers = merge_across_pages(all_results)

    # Optional: delete uploaded PDF after processing
    # os.remove(file_path)

    return JSONResponse(content=final_answers)

# --------------------------
# Start server
# --------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
