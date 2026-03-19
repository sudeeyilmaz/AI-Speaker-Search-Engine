import os
from pymilvus import connections, Collection, CollectionSchema, FieldSchema, DataType, utility

def init_milvus():
    connections.connect("default", host="milvus", port="19530")
    print(f"✅ Milvus bağlantısı başarılı.")

    collection_name = "audio_embeddings"

    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="media_path", dtype=DataType.VARCHAR, max_length=500),
        FieldSchema(name="timestamp", dtype=DataType.FLOAT),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=192),
    ]
    schema = CollectionSchema(fields, description="Audio embeddings collection")

    if not utility.has_collection(collection_name):
        print("🆕 Koleksiyon oluşturuluyor...")
        collection = Collection(name=collection_name, schema=schema)
        print("✅ Koleksiyon oluşturuldu.")
    else:
        collection = Collection(collection_name)
        print("ℹ️ Koleksiyon zaten mevcut.")

    return collection

def insert_embedding(collection_name,media_path,timestamp,embedding):
    collection = Collection(collection_name)
    data = [
        [media_path],
        [timestamp],
        [embedding]
    ]
    collection.insert(data)
    print(f"{media_path} için embedding eklendi.")


def embedding_exists(collection_name: str, media_path: str, timestamp: float) -> bool:
    collection = Collection(collection_name)
    expr = f'media_path == "{media_path}" and timestamp == {timestamp}'
    collection.load()
    results = collection.query(expr, output_fields=["media_path", "timestamp"])
    return len(results) > 0
