"""Tests for importing and listing personal text files."""

from knowledge_base import DocumentStore
from knowledge_base.cli import main


def test_cli_add_list_and_search(tmp_path, capsys) -> None:
    database = tmp_path / "private" / "notes.sqlite3"
    note = tmp_path / "transformer-notes.md"
    note.write_text("Self-attention relates tokens across a sequence.", encoding="utf-8")

    assert main(["add", "--database", str(database), "--file", str(note), "--source", "research"]) == 0
    assert "Added document 1" in capsys.readouterr().out
    assert main(["list", "--database", str(database)]) == 0
    assert "transformer-notes" in capsys.readouterr().out
    assert main(["search", "--database", str(database), "--query", "self-attention"]) == 0
    assert "research" in capsys.readouterr().out

    with DocumentStore(database) as store:
        assert store.get(1).content.startswith("Self-attention")
