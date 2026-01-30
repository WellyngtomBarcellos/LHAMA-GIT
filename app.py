from fastapi import FastAPI, UploadFile, File
import opennsfw2 as n2
import cv2
import numpy as np
import tempfile

app = FastAPI()
@app.get("/api/")
async def root():
    return {
        "ok": True
    }
@app.post("/api/moderate/image")
async def moderate_image(file: UploadFile = File(...)):
    # salva arquivo temporariamente
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        contents = await file.read()
        tmp.write(contents)
        tmp.flush()
        nsfw_score = n2.predict_image(tmp.name)
    return {"nsfw_probability": float(nsfw_score)}

@app.post("/api/moderate/video")
async def moderate_video(file: UploadFile = File(...)):
    # salva vídeo temporariamente
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        contents = await file.read()
        tmp.write(contents)
        tmp.flush()

        # usa o predict_video_frames do opennsfw2
        elapsed, scores = n2.predict_video_frames(tmp.name, frame_interval=8)
        # aqui você pode decidir agregar (avg, max, etc.)
        avg_score = float(sum(scores) / len(scores)) if scores else 0.0

    return {
        "elapsed_seconds_samples": elapsed,
        "scores_samples": scores,
        "average_nsfw": avg_score
    }
