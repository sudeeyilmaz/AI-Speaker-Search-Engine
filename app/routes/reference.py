from fastapi import APIRouter, File, UploadFile, Form, HTTPException
from services.audio_processing import prepare_audio_for_model
from services.model import model
import os
import json

router = APIRouter()

@router.post("/reference")
async def reference(file: UploadFile = File(None), ref_wav: str = Form(None)):
    if not file and not ref_wav:
        raise HTTPException(status_code=400, detail="Ses dosyası bulunamadı veya yüklenmedi.")

    try:
        if file:
            filename = file.filename
            temp_path = os.path.join("temp_uploads", filename)
            os.makedirs("temp_uploads", exist_ok=True)
            with open(temp_path, "wb") as f:
                f.write(await file.read())
            path = temp_path
        elif ref_wav and os.path.exists(ref_wav):
            path = ref_wav

        ref_signal = prepare_audio_for_model(path)
        ref_embedding = model.encode_batch(ref_signal)[0].squeeze().tolist()

        os.makedirs("uploads", exist_ok=True)
        base_name = os.path.splitext(os.path.basename(path))[0]
        output_json = f"uploads/{base_name}.json"

        with open(output_json, "w") as f:
            json.dump({"embedding": ref_embedding}, f, indent=2)

        if file and os.path.exists(path):
            os.remove(path)

        return {
            "success": True,
            "ref_json": output_json,
            "embedding": ref_embedding
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
