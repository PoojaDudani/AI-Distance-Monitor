import cv2
import math
import asyncio
import shutil
import os
import base64
import time
from fastapi import FastAPI, UploadFile, File, WebSocket
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO
from twilio.rest import Client
from dotenv import load_dotenv

# ================== INITIAL SETUP ==================
app = FastAPI()

load_dotenv()

TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN")
TWILIO_WHATSAPP_FROM = os.getenv("TWILIO_WHATSAPP_FROM")
TWILIO_WHATSAPP_TO = os.getenv("TWILIO_WHATSAPP_TO")
PUBLIC_BASE_URL = os.getenv("PUBLIC_BASE_URL")
ALERT_COOLDOWN = int(os.getenv("ALERT_COOLDOWN", 15))

twilio_client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)

# CORS Fix
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ================== STATIC FILES ==================
os.makedirs("uploads", exist_ok=True)
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")

# ================== LOAD MODEL ==================
model = YOLO("yolov8n.pt")

# Calibration
PX_TO_M = 60


# ================== UTILITY FUNCTIONS ==================
def get_dist_meters(p1, p2):
    dist_px = math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)
    return round(dist_px / PX_TO_M, 2)


def send_whatsapp_alert(message, image_url=None):
    try:
        if image_url:
            twilio_client.messages.create(
                body=message,
                from_=TWILIO_WHATSAPP_FROM,
                to=TWILIO_WHATSAPP_TO,
                media_url=[image_url],
            )
        else:
            twilio_client.messages.create(
                body=message,
                from_=TWILIO_WHATSAPP_FROM,
                to=TWILIO_WHATSAPP_TO,
            )
        print("WhatsApp alert sent successfully!")
    except Exception as e:
        print(f"Twilio Error: {e}")


# ================== ROUTES ==================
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


# ================== WEBSOCKET ==================
@app.websocket("/ws/alerts/{threshold}")
async def websocket_endpoint(websocket: WebSocket, threshold: int):
    await websocket.accept()

    video_files = [
        f for f in os.listdir("uploads")
        if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))
    ]

    if not video_files:
        await websocket.close()
        return

    video_files.sort(key=lambda x: os.path.getmtime(os.path.join("uploads", x)))
    video_path = f"uploads/{video_files[-1]}"

    cap = cv2.VideoCapture(video_path)

    last_alert_time = 0

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            results = model(frame, classes=[0], conf=0.25, verbose=False)
            centers, boxes = [], []

            for r in results:
                for box in r.boxes.xyxy:
                    x1, y1, x2, y2 = map(int, box)
                    cx, cy = int((x1 + x2) / 2), y2
                    centers.append((cx, cy))
                    boxes.append((x1, y1, x2, y2))
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)

            alert_detected = False
            violation_distance = None

            for i in range(len(centers)):
                for j in range(i + 1, len(centers)):
                    dist_m = get_dist_meters(centers[i], centers[j])
                    if dist_m <= threshold:
                        alert_detected = True
                        violation_distance = dist_m

                        cv2.rectangle(frame, boxes[i][:2], boxes[i][2:], (0, 0, 255), 3)
                        cv2.rectangle(frame, boxes[j][:2], boxes[j][2:], (0, 0, 255), 3)
                        cv2.line(frame, centers[i], centers[j], (0, 0, 255), 2)

                        cv2.putText(
                            frame,
                            f"{dist_m}m",
                            (int((centers[i][0] + centers[j][0]) / 2), centers[i][1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 0, 255),
                            2,
                        )

            # ================= ALERT HANDLING =================
            if alert_detected:
                current_time = time.time()

                if current_time - last_alert_time > ALERT_COOLDOWN:
                    image_filename = f"alert_{int(time.time())}.jpg"
                    image_path = os.path.join("uploads", image_filename)
                    cv2.imwrite(image_path, frame)

                    image_url = f"{PUBLIC_BASE_URL}/uploads/{image_filename}"

                    send_whatsapp_alert(
                        f"🚨 Distance Alert!\nDetected distance: {violation_distance}m\nThreshold: {threshold}m",
                        image_url,
                    )

                    last_alert_time = current_time

            log_msg = (
                f"⚠️ ALERT: {violation_distance}m"
                if alert_detected
                else f"Monitoring: {len(centers)} people"
            )

            _, buffer = cv2.imencode(".jpg", frame)
            jpg_as_text = base64.b64encode(buffer).decode("utf-8")

            await websocket.send_json(
                {
                    "image": jpg_as_text,
                    "log": log_msg,
                    "is_alert": alert_detected,
                }
            )

            await asyncio.sleep(0.03)

    except Exception as e:
        print(f"Error: {e}")

    finally:
        cap.release()
        await websocket.close()