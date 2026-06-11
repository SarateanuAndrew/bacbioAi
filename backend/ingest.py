"""
Ingestion script: loads PDFs into two ChromaDB collections.
  - "books"  <- BOOKS_DIR
  - "exams"  <- EXAMS_DIR
Also extracts images from book PDFs into data/images/ (skipped if already done).
Run: python backend/ingest.py
"""

import io
import json
import sys
from pathlib import Path

import chromadb
import fitz  # PyMuPDF
from PIL import Image as PILImage
from llama_index.core import Document, VectorStoreIndex, StorageContext
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

BOOKS_DIR = Path("C:/Users/acsir/OneDrive/Desktop/BioBook")
EXAMS_DIR = Path("C:/Users/acsir/OneDrive/Desktop/Bac Bio")
CHROMA_PATH = Path("data/index")
IMAGES_DIR = Path("data/images")
IMAGE_INDEX_PATH = IMAGES_DIR / "index.json"

EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
CHUNK_SIZE = 512
CHUNK_OVERLAP = 50
MIN_IMAGE_DIM = 100
MAX_IMAGE_DIM = 800


def get_embed_model() -> HuggingFaceEmbedding:
    print(f"Loading embedding model: {EMBED_MODEL_NAME}")
    return HuggingFaceEmbedding(model_name=EMBED_MODEL_NAME)


def load_pdf_pages(pdf_path: Path) -> list[Document]:
    """Load a PDF page by page, storing page_num (0-indexed) in metadata."""
    doc = fitz.open(str(pdf_path))
    documents = []
    for page_num in range(len(doc)):
        text = doc[page_num].get_text()
        if text.strip():
            documents.append(Document(
                text=text,
                metadata={
                    "file_name": pdf_path.name,
                    "file_path": str(pdf_path),
                    "page_num": page_num,
                },
                id_=f"{pdf_path.name}::page_{page_num}",
            ))
    doc.close()
    return documents


def ingest_collection(
    source_dir: Path,
    collection_name: str,
    embed_model: HuggingFaceEmbedding,
    chroma_client: chromadb.PersistentClient,
) -> None:
    if not source_dir.exists():
        print(f"[WARN] Directory not found, skipping '{collection_name}': {source_dir}")
        return

    pdf_files = list(source_dir.glob("*.pdf"))
    if not pdf_files:
        print(f"[WARN] No PDF files found in {source_dir}")
        return

    print(f"\n=== Ingesting '{collection_name}' collection ({len(pdf_files)} files) ===")

    try:
        chroma_client.delete_collection(collection_name)
    except Exception:
        pass
    chroma_collection = chroma_client.create_collection(collection_name)

    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    splitter = SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

    for pdf_path in sorted(pdf_files):
        print(f"  Loading: {pdf_path.name} ...", end=" ", flush=True)
        try:
            docs = load_pdf_pages(pdf_path)
            nodes = splitter.get_nodes_from_documents(docs)
            print(f"{len(nodes)} chunks", end=" ", flush=True)
            VectorStoreIndex(
                nodes,
                storage_context=storage_context,
                embed_model=embed_model,
                show_progress=False,
            )
            print("✓")
        except Exception as exc:
            print(f"ERROR: {exc}")

    print(f"  Collection '{collection_name}' ready.")


def _looks_like_qr_or_barcode(pil_img: PILImage.Image) -> bool:
    """Heuristic filter for QR codes / barcodes: they're near-square,
    high-contrast black-and-white images, unlike biology diagrams and
    photos which have continuous tones and varied colors."""
    w, h = pil_img.size
    if w == 0 or h == 0 or not (0.85 <= w / h <= 1.15):
        return False
    histogram = pil_img.convert("L").histogram()
    total = sum(histogram)
    dark_and_light = sum(histogram[:40]) + sum(histogram[215:])
    return total > 0 and dark_and_light / total > 0.92


def extract_book_images() -> None:
    if IMAGE_INDEX_PATH.exists():
        print("\n=== Images already extracted, skipping. ===")
        return

    if not BOOKS_DIR.exists():
        print(f"[WARN] Books directory not found, skipping image extraction: {BOOKS_DIR}")
        return

    pdf_files = list(BOOKS_DIR.glob("*.pdf"))
    if not pdf_files:
        return

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    index: dict[str, dict[str, list[str]]] = {}

    print(f"\n=== Extracting images from {len(pdf_files)} book PDFs ===")

    for pdf_path in sorted(pdf_files):
        doc = fitz.open(str(pdf_path))
        file_index: dict[str, list[str]] = {}
        img_count = 0

        for page_num in range(len(doc)):
            page = doc[page_num]
            raw_images = page.get_images(full=True)
            page_paths: list[str] = []

            for img_idx, img_info in enumerate(raw_images):
                xref = img_info[0]
                try:
                    base_img = doc.extract_image(xref)
                except Exception:
                    continue

                if base_img.get("width", 0) < MIN_IMAGE_DIM or base_img.get("height", 0) < MIN_IMAGE_DIM:
                    continue

                img_bytes = base_img["image"]
                img_ext = base_img["ext"]

                try:
                    pil_img = PILImage.open(io.BytesIO(img_bytes)).convert("RGB")
                    if _looks_like_qr_or_barcode(pil_img):
                        continue
                    if max(pil_img.size) > MAX_IMAGE_DIM:
                        pil_img.thumbnail((MAX_IMAGE_DIM, MAX_IMAGE_DIM))
                    buf = io.BytesIO()
                    pil_img.save(buf, format="JPEG", quality=85)
                    img_bytes = buf.getvalue()
                    img_ext = "jpeg"
                except Exception:
                    pass

                img_filename = f"{pdf_path.stem}_p{page_num}_i{img_idx}.{img_ext}"
                img_path = IMAGES_DIR / img_filename
                img_path.write_bytes(img_bytes)
                page_paths.append(str(img_path))
                img_count += 1

            if page_paths:
                file_index[str(page_num)] = page_paths

        doc.close()
        index[pdf_path.name] = file_index
        print(f"  {pdf_path.name}: {img_count} images extracted")

    IMAGE_INDEX_PATH.write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"  Image index saved to {IMAGE_INDEX_PATH}")


def main() -> None:
    CHROMA_PATH.mkdir(parents=True, exist_ok=True)
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    embed_model = get_embed_model()

    ingest_collection(BOOKS_DIR, "books", embed_model, chroma_client)
    ingest_collection(EXAMS_DIR, "exams", embed_model, chroma_client)
    extract_book_images()

    print("\nIngestare completă.")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent.parent))
    main()
