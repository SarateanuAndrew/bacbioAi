"""Run: python debug_images.py"""
import json
from pathlib import Path

# Check what's in the image index
index = json.loads(Path("data/images/index.json").read_text(encoding="utf-8"))
print("=== INDEX KEYS (first file, first 5 pages) ===")
for fname, pages in list(index.items())[:1]:
    print(f"file_name key: {repr(fname)}")
    for page, imgs in list(pages.items())[:5]:
        print(f"  page {page}: {len(imgs)} images")

# Check what metadata the retrieved nodes actually have
import chromadb
from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

embed = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
client = chromadb.PersistentClient(path="data/index")
collection = client.get_collection("books")
vs = ChromaVectorStore(chroma_collection=collection)
ctx = StorageContext.from_defaults(vector_store=vs)
idx = VectorStoreIndex.from_vector_store(vs, storage_context=ctx, embed_model=embed)
retriever = idx.as_retriever(similarity_top_k=3)

nodes = retriever.retrieve("Celula")
print("\n=== NODE METADATA ===")
for i, node in enumerate(nodes):
    print(f"Node {i}: {node.metadata}")
