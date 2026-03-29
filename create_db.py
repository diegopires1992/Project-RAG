import logging
import os
import json
from hashlib import sha256
from pathlib import Path

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

BASE_FOLDER = os.getenv("BASE_FOLDER", "base")
DB_PATH = os.getenv("DB_PATH", "db")
INDEX_MANIFEST_PATH = os.getenv(
    "INDEX_MANIFEST_PATH",
    str(Path(DB_PATH) / "index_manifest.json"),
)


def _normalize_source(source):
    if not source:
        return "unknown_source"
    return os.path.normpath(str(source)).replace("\\", "/").lower()


def _chunk_id(chunk):
    metadata = chunk.metadata or {}
    source_id = metadata.get("source_id", "unknown_source")
    page = metadata.get("page", "na")
    start_index = metadata.get("start_index", "na")
    raw = f"{source_id}|{page}|{start_index}|{chunk.page_content}"
    return sha256(raw.encode("utf-8")).hexdigest()


def _file_hash(file_path):
    hasher = sha256()
    path = Path(file_path)
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _load_manifest():
    manifest_path = Path(INDEX_MANIFEST_PATH)
    if not manifest_path.exists():
        return {}
    with manifest_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        logger.warning("Invalid manifest format. Rebuilding manifest from scratch.")
        return {}
    return data


def _save_manifest(manifest):
    manifest_path = Path(INDEX_MANIFEST_PATH)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)


def _group_documents_by_source(documents):
    grouped = {}
    source_paths = {}
    for doc in documents:
        source = doc.metadata.get("source")
        source_id = _normalize_source(source)
        grouped.setdefault(source_id, []).append(doc)
        source_paths[source_id] = source
    return grouped, source_paths


def _delete_sources(source_ids):
    if not source_ids:
        return
    db = Chroma(persist_directory=DB_PATH, embedding_function=OpenAIEmbeddings())
    for source_id in source_ids:
        existing = db.get(where={"source_id": source_id}, include=[])
        existing_ids = existing.get("ids", []) or []
        if existing_ids:
            logger.info(
                "Removing %d stale chunk(s) for deleted source '%s'.",
                len(existing_ids),
                source_id,
            )
            db.delete(ids=existing_ids)


def create_db():
    try:
        documents = load_documents()
    except Exception:
        logger.exception("Failed while loading documents from '%s'.", BASE_FOLDER)
        print("Failed to load source documents.")
        return

    if not documents:
        logger.warning("No documents found in '%s'. Skipping vector DB creation.", BASE_FOLDER)
        print("No documents found. Add PDFs to the base folder and try again.")
        return

    grouped_docs, source_paths = _group_documents_by_source(documents)

    try:
        manifest = _load_manifest()
    except Exception:
        logger.exception("Failed to load manifest '%s'.", INDEX_MANIFEST_PATH)
        print("Failed to read index manifest.")
        return

    current_source_ids = set(grouped_docs.keys())
    manifest_source_ids = set(manifest.keys())
    removed_source_ids = manifest_source_ids - current_source_ids

    try:
        _delete_sources(removed_source_ids)
    except Exception:
        logger.exception("Failed to remove stale vectors for removed files.")
        print("Failed to remove stale vectors for removed files.")
        return

    for source_id in removed_source_ids:
        manifest.pop(source_id, None)

    source_hashes = {}
    changed_source_ids = []
    for source_id, path_str in source_paths.items():
        try:
            source_hash = _file_hash(path_str)
        except Exception:
            logger.exception("Failed to hash source file '%s'.", path_str)
            print(f"Failed to hash source file: {path_str}")
            return
        source_hashes[source_id] = source_hash
        if manifest.get(source_id) != source_hash:
            changed_source_ids.append(source_id)

    if not changed_source_ids:
        logger.info("No file changes detected. Vector DB is up to date.")
        print("No changes detected. Vector database is already up to date.")
        return

    changed_documents = []
    for source_id in changed_source_ids:
        changed_documents.extend(grouped_docs[source_id])

    try:
        chunks = split_chunks(changed_documents)
    except Exception:
        logger.exception("Failed while splitting documents into chunks.")
        print("Failed to split documents into chunks.")
        return

    if not chunks:
        logger.warning("Chunk generation returned zero chunks. Skipping vector DB creation.")
        print("No chunks generated from input documents.")
        return

    success = vectorize_chunks(chunks)
    if not success:
        return

    for source_id in changed_source_ids:
        manifest[source_id] = source_hashes[source_id]

    try:
        _save_manifest(manifest)
    except Exception:
        logger.exception("Failed to save manifest '%s'.", INDEX_MANIFEST_PATH)
        print("Failed to save index manifest.")
        return

    logger.info(
        "Index update finished for %d changed source file(s).",
        len(changed_source_ids),
    )

def load_documents():
    logger.info("Loading PDF documents from '%s'.", BASE_FOLDER)
    loader = PyPDFDirectoryLoader(BASE_FOLDER, glob="*.pdf")
    documents = loader.load()
    logger.info("Loaded %d document(s).", len(documents))
    return documents

def split_chunks(documents):
    logger.info("Splitting %d document(s) into chunks.", len(documents))
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=500,
        length_function=len,
        add_start_index=True
    )
    chunks = text_splitter.split_documents(documents)
    for chunk in chunks:
        source_id = _normalize_source(chunk.metadata.get("source"))
        chunk.metadata["source_id"] = source_id
    print(len(chunks))
    logger.info("Generated %d chunk(s).", len(chunks))
    return chunks

def vectorize_chunks(chunks):
    try:
        logger.info("Creating/updating vector DB at '%s' with %d chunk(s).", DB_PATH, len(chunks))
        db = Chroma(persist_directory=DB_PATH, embedding_function=OpenAIEmbeddings())

        grouped = {}
        for chunk in chunks:
            source_id = chunk.metadata.get("source_id", "unknown_source")
            grouped.setdefault(source_id, []).append(chunk)

        for source_id, source_chunks in grouped.items():
            existing = db.get(where={"source_id": source_id}, include=[])
            existing_ids = existing.get("ids", []) or []
            if existing_ids:
                logger.info(
                    "Removing %d existing chunk(s) for source '%s'.",
                    len(existing_ids),
                    source_id,
                )
                db.delete(ids=existing_ids)

            new_ids = [_chunk_id(chunk) for chunk in source_chunks]
            db.add_documents(documents=source_chunks, ids=new_ids)
            logger.info(
                "Upserted %d chunk(s) for source '%s'.",
                len(source_chunks),
                source_id,
            )
    except Exception:
        logger.exception("Failed while writing vectors to '%s'.", DB_PATH)
        print("Failed to create vector database.")
        return False
    print("Vector database created")
    logger.info("Vector database created successfully.")
    return True

if __name__ == "__main__":
    create_db()
