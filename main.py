import cv2
import math
import asyncio
import shutil
import os
import base64
from fastapi import FastAPI, UploadFile, File, WebSocket
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO

app = FastAPI()

# Fix for 403 Forbidden and connection issues
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load YOLOv8 model
model = YOLO('yolov8n.pt')
os.makedirs("uploads", exist_ok=True)

# Calibration: 1 meter is approximately 60 pixels in your office view
PX_TO_M = 60 

def get_dist_meters(p1, p2): 
    dist_px = math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)
    return round(dist_px / PX_TO_M, 2)

@app.get("/")
async def get():
    paths_to_check = ["index.html", "static/index.html"]
    for path in paths_to_check:
        if os.path.exists(path):
            with open(path) as f:
                return HTMLResponse(content=f.read())
    return HTMLResponse(content="<h1>Error: index.html not found!</h1>", status_code=404)

@app.post("/upload")
async def upload_video(file: UploadFile = File(...)):
    file_path = f"uploads/{file.filename}"
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    return {"filename": file.filename, "status": "Uploaded Successfully"}

@app.websocket("/ws/alerts/{threshold}")
async def websocket_endpoint(websocket: WebSocket, threshold: int):
    await websocket.accept()
    video_files = [f for f in os.listdir("uploads") if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))]
    if not video_files:
        await websocket.close()
        return
    
    video_files.sort(key=lambda x: os.path.getmtime(os.path.join("uploads", x)))
    video_path = f"uploads/{video_files[-1]}"
    cap = cv2.VideoCapture(video_path)

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break

            results = model(frame, classes=[0], conf=0.25, verbose=False)
            centers, boxes = [], []

            for r in results:
                for box in r.boxes.xyxy:
                    x1, y1, x2, y2 = map(int, box)
                    cx, cy = int((x1 + x2) / 2), y2
                    centers.append((cx, cy))
                    boxes.append((x1, y1, x2, y2))
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)

            log_msg, alert_detected = f"Monitoring: {len(centers)} people", False

            for i in range(len(centers)):
                for j in range(i + 1, len(centers)):
                    dist_m = get_dist_meters(centers[i], centers[j])
                    if dist_m <= threshold:
                        alert_detected = True
                        log_msg = f"⚠️ ALERT: Proximity violation! {dist_m}m"
                        cv2.rectangle(frame, (boxes[i][0], boxes[i][1]), (boxes[i][2], boxes[i][3]), (0, 0, 255), 3)
                        cv2.rectangle(frame, (boxes[j][0], boxes[j][1]), (boxes[j][2], boxes[j][3]), (0, 0, 255), 3)
                        cv2.line(frame, centers[i], centers[j], (0, 0, 255), 2)
                        cv2.putText(frame, f"{dist_m}m", (int((centers[i][0]+centers[j][0])/2), centers[i][1]-10), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            _, buffer = cv2.imencode('.jpg', frame)
            jpg_as_text = base64.b64encode(buffer).decode('utf-8')

            if websocket.client_state.name == "CONNECTED":
                await websocket.send_json({"image": jpg_as_text, "log": log_msg, "is_alert": alert_detected})
            else: break
            await asyncio.sleep(0.03)
            
    except Exception as e: print(f"Error: {e}")
    finally:
        cap.release()
        if websocket.client_state.name == "CONNECTED": await websocket.close()