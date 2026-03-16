import argparse
from pathlib import Path

from data_loader import DocumentLoader
from retriever import HybridRetriever


def build_index(
    data_dir: Path,
    index_dir: Path,
    embedding_model: str,
    chunk_size: int,
    overlap: int,
    collection_name: str,
) -> int:
    loader = DocumentLoader(data_dir, chunk_size=chunk_size, overlap=overlap)
    documents = loader.load_documents()

    retriever = HybridRetriever(
        persist_dir=index_dir,
        collection_name=collection_name,
        embedding_model=embedding_model,
    )
    retriever.build_index(documents)
    return len(documents)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the ChromaDB index for RAG.")
    parser.add_argument("--data-dir", default="data", help="Path to data folder")
    parser.add_argument(
        "--index-dir", default="vector_store", help="Path to persist vector store"
    )
    parser.add_argument(
        "--embedding-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="SentenceTransformer model name",
    )
    parser.add_argument("--chunk-size", type=int, default=1200)
    parser.add_argument("--overlap", type=int, default=150)
    parser.add_argument("--collection", default="thai_securities")

    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parents[1]
    data_dir = (base_dir / args.data_dir).resolve()
    index_dir = (base_dir / args.index_dir).resolve()

    count = build_index(
        data_dir=data_dir,
        index_dir=index_dir,
        embedding_model=args.embedding_model,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        collection_name=args.collection,
    )

    print(f"Indexed {count} chunks into {index_dir}")


if __name__ == "__main__":
    main()
