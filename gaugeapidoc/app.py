from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import uvicorn
import numpy as np
import cv2
import re
import easyocr
from ultralytics import YOLO

# ----------------------------------------------------------------------
# LOAD YOLO MODEL
# ----------------------------------------------------------------------
model = YOLO("best.pt")

# Setup OCR (EasyOCR only)
reader = easyocr.Reader(['en'])

app = FastAPI(title="Gauge Water Level API (EasyOCR + Shape AI)")


# ----------------------------------------------------
# CLEAN OCR TEXT
# ----------------------------------------------------
def clean_text(t: str) -> str:
    d = re.sub(r"\D", "", t)
    return d[:2] if len(d) > 2 else d


# ----------------------------------------------------
# COUNT HOLES (LOOPS)
# ----------------------------------------------------
def count_loops(bin_img):
    inv = 255 - bin_img
    conts, _ = cv2.findContours(inv, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    loops = 0
    for c in conts:
        area = cv2.contourArea(c)   # ✅ FIXED
        if 30 < area < 5000:
            loops += 1
    return loops



# ----------------------------------------------------
# SHAPE-BASED DIGIT CLASSIFIER
# ----------------------------------------------------
def classify_digit_shape(bin_img):
    h, w = bin_img.shape
    ratio = h / max(w, 1)
    loops = count_loops(bin_img)

    if loops == 2:
        return 8
    if loops == 1:
        upper = bin_img[:h//2, :]
        if count_loops(upper) == 1:
            return 9
        else:
            return 6

    edges = cv2.Canny(bin_img, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=20,
                            minLineLength=10, maxLineGap=3)
    line_count = 0 if lines is None else len(lines)

    if ratio > 1.8 and w < 40:
        return 1
    if line_count >= 2 and loops == 0 and ratio < 1.5:
        return 7
    if line_count >= 3:
        return 4

    if ratio < 1.4:
        if np.sum(bin_img[:h//2]) < np.sum(bin_img[h//2:]):
            return 2
        else:
            return 3

    return None


# ----------------------------------------------------
# HEALTH ENDPOINT
# ----------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok"}


# ----------------------------------------------------
# PREDICT ENDPOINT
# ----------------------------------------------------
@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    # Load image
    content = await file.read()
    img_array = np.frombuffer(content, np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    if img is None:
        return {"error": "Invalid image"}

    # YOLO detect
    results = model.predict(img, conf=0.4, verbose=False)[0]

    ruler_box = None
    value_boxes = []

    for box in results.boxes:
        cls = int(box.cls[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        if cls == 0:
            ruler_box = (x1, y1, x2, y2)
        else:
            value_boxes.append((x1, y1, x2, y2))

    if ruler_box is None:
        return {"error": "Ruler not detected"}
    if len(value_boxes) == 0:
        return {"error": "No digit boxes detected"}

    # Distance ruler → lowest digit
    bx1, by1, bx2, by2 = ruler_box
    blue_bottom = by2
    lowest_green_bottom = max(v[3] for v in value_boxes)
    distance_pixels = blue_bottom - lowest_green_bottom

    # OCR logic
    digit_values = []
    digit_pixels = []

    for (vx1, vy1, vx2, vy2) in value_boxes:

        pad = 5
        y1c = max(0, vy1 - pad)
        y2c = min(img.shape[0], vy2 + pad)
        x1c = max(0, vx1 - pad)
        x2c = min(img.shape[1], vx2 + pad)
        crop = img[y1c:y2c, x1c:x2c]

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        big = cv2.resize(gray, None, fx=2, fy=2)
        _, bin_img = cv2.threshold(big, 0, 255,
                                   cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # EasyOCR
        easy = reader.readtext(cv2.cvtColor(bin_img, cv2.COLOR_GRAY2RGB))
        best = None
        best_prob = 0

        for _, text, prob in easy:
            t = clean_text(text)
            if t.isdigit() and prob > best_prob:
                best = t
                best_prob = prob

        # Shape fallback (no tesseract anymore)
        if not best:
            pred = classify_digit_shape(bin_img)
            if pred is not None:
                best = str(pred)

        if best and best.isdigit():
            val = int(best)
            cy = (vy1 + vy2) // 2
            digit_values.append(val)
            digit_pixels.append(cy)

    if len(digit_values) < 2:
        return {"error": "Need at least 2 digits"}

    # Waterline = bottom-most digit
    last_box = max(value_boxes, key=lambda b: b[3])
    water = float(last_box[3])

    vals = np.array(digit_values, float)
    pix = np.array(digit_pixels, float)
    idx = np.argsort(pix)
    vals_sorted = vals[idx]
    pix_sorted = pix[idx]

    # Exact match
    if water in pix_sorted:
        water_level = float(vals_sorted[pix_sorted == water][0])
    else:
        above = np.where(pix_sorted < water)[0]
        below = np.where(pix_sorted > water)[0]

        if len(above) == 0 or len(below) == 0:
            water_level = float(vals_sorted[-1])
        else:
            u = above[-1]
            l = below[0]
            ratio = (water - pix_sorted[u]) / (pix_sorted[l] - pix_sorted[u])
            water_level = vals_sorted[u] + ratio * (vals_sorted[l] - vals_sorted[u])

    # Distance correction
    dp = float(distance_pixels)
    correction = 0.0

    if dp > 50:
        if 51 <= dp <= 60: correction = 0.9
        elif 61 <= dp <= 70: correction = 0.8
        elif 71 <= dp <= 80: correction = 0.6
        elif 81 <= dp <= 90: correction = 0.4
        elif 91 <= dp <= 100: correction = 0.2

    water_level -= correction

    return {"message": f"Water Level is {round(water_level, 2)} Units"}



# Run local only
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
