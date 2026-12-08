"""CLI indexer for Visual-Memory-RAG with collection cataloging and metadata tagging."""
from __future__ import annotations

import argparse
from pathlib import Path

from src.retrieval import VisualRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description="Indexe un corpus visuel avec Byaldi et Visual-Memory-RAG")
    parser.add_argument("--input", required=True, help="Chemin vers le dossier d'images ou fichier PDF")
    parser.add_argument("--index-name", default="demo", help="Nom de l'index Byaldi")
    parser.add_argument("--index-root", default=".byaldi", help="Dossier racine des index")
    parser.add_argument("--model", default="vidore/colqwen2-v1.0", help="Checkpoint du modèle ColPali/ColQwen2")
    parser.add_argument("--collection", default="default", help="Nom de la collection dans la mémoire visuelle")
    parser.add_argument("--tags", nargs="*", default=[], help="Tags associés à ces documents (ex: architecture finance doc)")
    parser.add_argument("--overwrite", action="store_true", help="Écraser un index existant du même nom")
    parser.add_argument("--mock", action="store_true", help="Mode mock sans téléchargement de modèle")
    args = parser.parse_args()

    retriever = VisualRetriever(model_name=args.model, index_root=args.index_root, mock=args.mock)
    print(f"[*] Démarrage de l'indexation de '{args.input}' dans l'index '{args.index_name}'...")
    retriever.index(
        input_path=args.input,
        index_name=args.index_name,
        overwrite=args.overwrite,
        collection_name=args.collection,
        tags=args.tags
    )
    print(f"[+] Index créé avec succès dans : {args.index_root}/{args.index_name}")
    print(f"[+] Collection '{args.collection}' synchronisée dans la mémoire visuelle.")
    print(f"[+] Pour lancer l'application : python app.py --index-name {args.index_name}")


if __name__ == "__main__":
    main()
