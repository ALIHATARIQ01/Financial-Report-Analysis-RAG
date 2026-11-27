"""Run the full offline processing pipeline after the data has been downloaded.

    python -m src.build_index
Stages: HTML text -> tables -> Company Facts -> chunks -> embeddings/vector index.
"""
import argparse

from src import chunking, companyfacts_parser, html_processor, table_extractor, vector_store


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-vectors", action="store_true", help="build everything except the vector index")
    args = ap.parse_args()
    print("[1/5] Extracting text sections");  html_processor.process_all()
    print("[2/5] Extracting financial tables");  table_extractor.process_all()
    print("[3/5] Parsing SEC Company Facts");  companyfacts_parser.process_all()
    print("[4/5] Chunking text and tables");  chunking.build_chunks()
    if not args.skip_vectors:
        print("[5/5] Embedding + vector index");  vector_store.build_vector_index()


if __name__ == "__main__":
    main()
