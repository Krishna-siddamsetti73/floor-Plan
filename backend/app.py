from fastapi import FastAPI, UploadFile, File
import shutil
import os
from processing.preprocess import preprocess_image
from processing.walls import extract_walls
from processing.polygons import detect_room_polygons

app = FastAPI()

UPLOAD_FOLDER = "uploads"

@app.get("/")
def home():
    return {"message": "Floor Plan AI Backend Running"}

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):

    file_path = os.path.join(
        UPLOAD_FOLDER,
        file.filename
    )

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # preprocess image
    processed_path = preprocess_image(file_path)
    wall_path = extract_walls(processed_path)
    polygon_result = detect_room_polygons(wall_path)
 
    return {
    "filename": file.filename,
    "saved_at": file_path,
    "processed_image": processed_path,
    "walls_image": wall_path,
    "polygon_result": polygon_result
}