import os
from fastapi import APIRouter, HTTPException
from services.audio_processing import prepare_audio_for_model
from services.model import model
import json
from models import FolderInput

router = APIRouter()
@router.post("/folder_embedding")
async def folder_scene(data: FolderInput):
    try:
        if not os.path.exists(data.folder_path):
            raise HTTPException(status_code=400, detail="Geçerli bir klasör yolu belirtin.")

        sr = 16000
        chunk_duration = 10
        samples_per_chunk = sr * chunk_duration
        embedding_data_list = []
        existing_segments = set()

        if os.path.exists(data.output_json):
            with open(data.output_json, "r") as f:
                embedding_data_list = json.load(f)
                existing_segments = set((item["media_path"], item["timestamp"]) for item in embedding_data_list)

        results = []

        for root, _, files in os.walk(data.folder_path):
            for file in files:
                if not file.lower().endswith(('.mp4', '.wav', '.mp3', '.flac')):
                    continue
                full_path = os.path.abspath(os.path.join(root, file))
                try:
                    print(f"🎧 {full_path} işleniyor...")
                    waveform = prepare_audio_for_model(full_path)
                    total_samples = waveform.shape[1]
                    total_chunks = total_samples // samples_per_chunk

                    new_segments = 0
                    for i in range(total_chunks):
                        start = i * samples_per_chunk
                        end = start + samples_per_chunk
                        timestamp = round(start / sr, 2)

                        if (full_path, timestamp) in existing_segments:
                            continue

                        chunk = waveform[:, start:end]
                        embedding = model.encode_batch(chunk).squeeze().tolist()

                        embedding_data_list.append({
                            "media_path": full_path,
                            "timestamp": timestamp,
                            "audio_embedding": embedding
                        })
                        new_segments += 1

                    with open(data.output_json, "w") as f:
                        json.dump(embedding_data_list, f, indent=4)

                    results.append({
                        "file": full_path,
                        "status": "success",
                        "segments": new_segments
                    })

                except Exception as e:
                    results.append({
                        "file": full_path,
                        "status": "failed",
                        "error": str(e)
                    })

        return {
            "message": "Tüm dosyalar segmentlenip işlendi.",
            "output_json": data.output_json,
            "processed_files": results
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))