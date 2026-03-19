from pydantic import BaseModel
from typing import List, Optional

class RefScenePaths(BaseModel):
    ref_json: str
    scene_json: str

class FolderInput(BaseModel):
    folder_path: str
    output_json: Optional[str] = "scene_embeddings_segmented.json"

class SceneEmbeddingRequest(BaseModel):
    video_files: List[str]
    output_json: Optional[str] = "SAHNE_DENE.json"
