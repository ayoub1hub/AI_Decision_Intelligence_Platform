"""Command line tools for adding and searching local text documents."""

from __future__ import annotations

import argparse
from pathlib import Path

from knowledge_base import Document, DocumentStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="knowledge_base", description="Manage a local document library")
    commands = parser.add_subparsers(dest="command", required=True)

    add = commands.add_parser("add", help="import a UTF-8 text or Markdown file")
    add.add_argument("--database", type=Path, default=Path("knowledge_base.sqlite3"))
    add.add_argument("--file", type=Path, required=True)
    add.add_argument("--title", help="document title (defaults to the filename)")
    add.add_argument("--source", help="optional label such as notes or project-docs")

    listing = commands.add_parser("list", help="list stored documents")
    listing.add_argument("--database", type=Path, default=Path("knowledge_base.sqlite3"))
    listing.add_argument("--limit", type=int, default=50)

    search = commands.add_parser("search", help="search document titles and text")
    search.add_argument("--database", type=Path, default=Path("knowledge_base.sqlite3"))
    search.add_argument("--query", required=True)
    search.add_argument("--limit", type=int, default=20)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "add":
            if args.file.suffix.lower() not in {".txt", ".md", ".markdown"}:
                raise ValueError("only .txt and Markdown files are supported")
            content = args.file.read_text(encoding="utf-8")
            with DocumentStore(args.database) as store:
                document = store.add(
                    Document(
                        title=args.title or args.file.stem,
                        content=content,
                        source=args.source,
                    )
                )
            print(f"Added document {document.id}: {document.title}")
        elif args.command == "list":
            with DocumentStore(args.database) as store:
                documents = store.list_documents(limit=args.limit)
            for document in documents:
                print(f"{document.id}\t{document.title}\t{document.source or ''}")
        else:
            with DocumentStore(args.database) as store:
                documents = store.search(args.query, limit=args.limit)
            for document in documents:
                print(f"{document.id}\t{document.title}\t{document.source or ''}")
        return 0
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 2
