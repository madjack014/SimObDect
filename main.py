import io

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, Response
from PIL import Image, ImageOps
from ultralytics import YOLO

app = FastAPI(title="Object Detection API")
model = YOLO("yolov8n.pt")  # Maybe later i swap for fine-tuned weights


def read_image(data: bytes) -> Image.Image:
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
    return img.convert("RGB")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse("index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/detect")
async def detect(file: UploadFile = File(...), conf: float = 0.25):
    r = model(read_image(await file.read()), conf=conf)[0]
    return {
        "detections": [
            {
                "label": r.names[int(b.cls)],
                "confidence": round(float(b.conf), 3),
                "box": [round(v, 1) for v in b.xyxy[0].tolist()],
            }
            for b in r.boxes
        ],
        "inference_ms": round(r.speed["inference"], 1),
    }


@app.post("/detect/image")
async def detect_image(file: UploadFile = File(...), conf: float = 0.25):
    r = model(read_image(await file.read()), conf=conf)[0]
    buf = io.BytesIO()
    Image.fromarray(r.plot()[:, :, ::-1]).save(buf, format="JPEG")  # BGR -> RGB
    return Response(buf.getvalue(), media_type="image/jpeg")
