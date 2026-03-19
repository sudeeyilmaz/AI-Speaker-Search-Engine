from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager
from fastapi.responses import FileResponse
import logging

from routes import reference, folder, scene, scan
from services.milvus_client import init_milvus

logger = logging.getLogger("uvicorn")

@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.milvus_collection = init_milvus()
        logger.info("Milvus bağlantısı ve koleksiyon hazır.")
    except Exception as e:
        logger.error(f"Milvus başlatılırken hata: {e}")
        app.state.milvus_collection = None
    yield
    

app = FastAPI(title="Ses Karşılaştırma API", lifespan=lifespan)

# CORS ayarları
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routerlar
app.include_router(reference.router, prefix="/api", tags=["reference"])
app.include_router(folder.router, prefix="/api", tags=["folder"])
app.include_router(scene.router, prefix="/api", tags=["scene"])
app.include_router(scan.router, prefix="/api", tags=["scan"])

@app.get("/")
async def home():
    return FileResponse("index.html")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="localhost", port=8000)