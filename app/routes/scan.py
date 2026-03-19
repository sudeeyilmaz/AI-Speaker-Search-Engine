from fastapi import APIRouter, File, UploadFile, Form, HTTPException
from services.audio_processing import prepare_audio_for_model
from services.model import model
from services.embedding import load_embedding_from_json, load_scene_embeddings, process_embeddings
from models import RefScenePaths
from fastapi.responses import JSONResponse

router = APIRouter()

@router.post("/tara")
async def tara(payload: RefScenePaths):
    try:
        ref = load_embedding_from_json(payload.ref_json)
        scene = load_scene_embeddings(payload.scene_json)
        sonuc = process_embeddings(scene, ref)
        return sonuc
    except Exception as e:
        return JSONResponse(status_code=500, content={"hata": str(e)})