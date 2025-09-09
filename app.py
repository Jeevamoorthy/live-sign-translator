# app.py

import base64
import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from src.infer import InferencePipeline
import uvicorn
import logging
import json

logging.basicConfig(level=logging.INFO)
app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")

try:
    pipeline = InferencePipeline()
    logging.info("InferencePipeline loaded successfully.")
except Exception as e:
    logging.error(f"Failed to load InferencePipeline: {e}")
    pipeline = None

@app.get("/")
async def get_index():
    with open("static/index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    logging.info("Client connected to WebSocket.")
    
    if pipeline is None:
        await websocket.close(code=1011, reason="Inference pipeline not available")
        return

    try:
        while True:
            data = await websocket.receive_text()
            
            try:
                message = json.loads(data)
                if isinstance(message, dict) and message.get('action') == 'clear':
                    logging.info("Clear command received from client.")
                    pipeline.clear_word()
                    continue
            except json.JSONDecodeError:
                pass # It's an image frame, not a command

            try:
                _, b64_data = data.split(",", 1)
            except ValueError:
                await websocket.send_json({"error": "Invalid frame format"})
                continue

            frame_bytes = base64.b64decode(b64_data)
            np_arr = np.frombuffer(frame_bytes, np.uint8)
            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            
            if frame is None:
                continue

            out = pipeline.process_frame(frame)
            await websocket.send_json(out)

    except WebSocketDisconnect:
        logging.info("Client disconnected.")
    except Exception as e:
        logging.exception(f"An error occurred in the WebSocket: {e}")
        await websocket.close(code=1011)

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)