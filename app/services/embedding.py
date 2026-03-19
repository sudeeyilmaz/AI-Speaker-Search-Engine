import json
import torch
import numpy as np
import os
from sklearn.mixture import GaussianMixture
from services.model import model
def save_embedding_to_json(embedding_tensor, out_filename):
    embedding = embedding_tensor.squeeze().detach().cpu().numpy().tolist()
    with open(out_filename, "w") as f:
        json.dump({"embedding": embedding}, f)

def load_embedding_from_json(filename):
    with open(filename, "r") as f:
        data = json.load(f)
    return torch.tensor(np.array(data["embedding"]))

def load_scene_embeddings(filename):
    with open(filename, "r") as f:
        return json.load(f)

def calculate_similarity(embedding1, embedding2):
    similarity = model.similarity(embedding1, embedding2)
    return similarity.item()

def calculate_threshold(scores):
    X = np.array(scores).reshape(-1, 1)
    gmm = GaussianMixture(n_components=2, random_state=0).fit(X)
    return max(np.mean(gmm.means_), 0.45)

def process_embeddings(scene_embeddings, ref_embedding):
    results = []
    score_list = []

    for segment in scene_embeddings:
        segment_embedding = torch.tensor(segment["audio_embedding"])
        score = calculate_similarity(ref_embedding, segment_embedding)
        score_list.append(score)
        results.append({
            "media_path": os.path.abspath(segment["media_path"]),
            "timestamp": segment["timestamp"],
            "score": round(score, 4)
        })

    threshold = calculate_threshold(score_list)
    matches = [r for r in sorted(results, key=lambda x: x["score"], reverse=True) if r["score"] > threshold]

    final_result = {
        "threshold": round(threshold, 4),
        "match_count": len(matches),
        "matches": matches
    }

    with open("tara_sonuclari.json", "w", encoding="utf-8") as f:
        json.dump(final_result, f, indent=4, ensure_ascii=False)

    return final_result