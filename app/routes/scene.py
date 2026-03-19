
from fastapi import APIRouter, HTTPException
from services.audio_processing import prepare_audio_for_model
from services.model import model
import os
import json
from models import SceneEmbeddingRequest
from services.milvus_client import insert_embedding,embedding_exists

router = APIRouter()

@router.post("/scene_embedding")
async def segment_scene(data: SceneEmbeddingRequest):
    try:
        sr = 16000
        chunk_duration = 10
        samples_per_chunk = sr * chunk_duration
        embedding_data_list = []

        if os.path.exists(data.output_json):
            with open(data.output_json, "r") as f:
                embedding_data_list = json.load(f)
                #existing_segments = set((item["media_path"], item["timestamp"]) for item in embedding_data_list)

        processed_files = []

        for video_file in data.video_files:
            full_path = os.path.abspath(video_file)
            if not os.path.exists(full_path):
                continue
            try:
                print(f"🎧 {video_file} işleniyor...")
                waveform = prepare_audio_for_model(full_path)
                total_samples = waveform.shape[1]
                total_chunks = total_samples // samples_per_chunk

                for i in range(total_chunks):
                    start = i * samples_per_chunk
                    end = start + samples_per_chunk
                    timestamp = round(start / sr, 2)

                    #if (full_path, timestamp) in existing_segments:
                     #   continue

                    chunk = waveform[:, start:end]
                    embedding = model.encode_batch(chunk).squeeze().tolist()

                    if embedding_exists("audio_embeddings", full_path, timestamp):
                        print(f"⚠️ {full_path} @ {timestamp} zaten Milvus'ta var, atlanıyor.")
                        continue 

                    embedding_entry = {
                        "media_path": full_path,
                        "timestamp": timestamp,
                        "audio_embedding": embedding
                    }
                    embedding_data_list.append(embedding_entry)
                    
                    insert_embedding(
                        collection_name="audio_embeddings",
                        media_path=full_path,
                        timestamp=timestamp,
                        embedding=embedding
                    )
                with open(data.output_json, "w") as f:
                    json.dump(embedding_data_list, f, indent=4)

                processed_files.append({
                    "file": full_path,
                    "status": "success",
                    "segments": total_chunks
                })

            except Exception as e:
                processed_files.append({
                    "file": full_path,
                    "status": "failed",
                    "error": str(e)
                })

        return {
            "message": f"İşlem tamamlandı. '{data.output_json}' güncellendi.",
            "output_json": data.output_json,
            "processed_files": processed_files,
            "total_segments": len(embedding_data_list)
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))