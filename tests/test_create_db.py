import create_db


class FakeDoc:
    def __init__(self, page_content, metadata):
        self.page_content = page_content
        self.metadata = metadata


class FakeChunk:
    def __init__(self, page_content, metadata):
        self.page_content = page_content
        self.metadata = metadata


def test_create_db_indexes_only_changed_sources(monkeypatch):
    calls = []
    doc = FakeDoc("doc-content", {"source": r"base\Doc1.pdf"})

    monkeypatch.setattr(create_db, "load_documents", lambda: [doc])
    monkeypatch.setattr(create_db, "_load_manifest", lambda: {})
    monkeypatch.setattr(create_db, "_file_hash", lambda _path: "hash-doc1")
    monkeypatch.setattr(create_db, "_delete_sources", lambda source_ids: calls.append(("delete_sources", source_ids)))

    def fake_split_chunks(documents):
        calls.append(("split", documents))
        return [FakeChunk("chunk", {"source_id": "base/doc1.pdf", "page": 0, "start_index": 0})]

    def fake_vectorize_chunks(chunks):
        calls.append(("vectorize", chunks))
        return True

    saved = {}

    def fake_save_manifest(manifest):
        saved.update(manifest)

    monkeypatch.setattr(create_db, "split_chunks", fake_split_chunks)
    monkeypatch.setattr(create_db, "vectorize_chunks", fake_vectorize_chunks)
    monkeypatch.setattr(create_db, "_save_manifest", fake_save_manifest)

    create_db.create_db()

    assert calls[0] == ("delete_sources", set())
    assert calls[1][0] == "split"
    assert calls[1][1] == [doc]
    assert calls[2][0] == "vectorize"
    assert saved == {"base/doc1.pdf": "hash-doc1"}


def test_create_db_skips_when_no_changes(monkeypatch, capsys):
    doc = FakeDoc("doc-content", {"source": r"base\Doc1.pdf"})

    monkeypatch.setattr(create_db, "load_documents", lambda: [doc])
    monkeypatch.setattr(create_db, "_load_manifest", lambda: {"base/doc1.pdf": "hash-doc1"})
    monkeypatch.setattr(create_db, "_file_hash", lambda _path: "hash-doc1")
    monkeypatch.setattr(create_db, "_delete_sources", lambda _source_ids: None)

    called = {"split": False, "vectorize": False, "save": False}

    monkeypatch.setattr(create_db, "split_chunks", lambda _documents: called.update(split=True))
    monkeypatch.setattr(create_db, "vectorize_chunks", lambda _chunks: called.update(vectorize=True))
    monkeypatch.setattr(create_db, "_save_manifest", lambda _manifest: called.update(save=True))

    create_db.create_db()

    output = capsys.readouterr().out
    assert "already up to date" in output
    assert called == {"split": False, "vectorize": False, "save": False}


def test_create_db_removes_stale_sources(monkeypatch):
    doc = FakeDoc("doc-content", {"source": r"base\Doc1.pdf"})
    removed = {}

    monkeypatch.setattr(create_db, "load_documents", lambda: [doc])
    monkeypatch.setattr(
        create_db,
        "_load_manifest",
        lambda: {"base/doc1.pdf": "hash-doc1", "base/old.pdf": "old-hash"},
    )
    monkeypatch.setattr(create_db, "_file_hash", lambda _path: "hash-doc1")

    def fake_delete_sources(source_ids):
        removed["ids"] = source_ids

    monkeypatch.setattr(create_db, "_delete_sources", fake_delete_sources)
    monkeypatch.setattr(create_db, "split_chunks", lambda _documents: [])
    monkeypatch.setattr(create_db, "vectorize_chunks", lambda _chunks: True)

    create_db.create_db()

    assert removed["ids"] == {"base/old.pdf"}


def test_load_documents(monkeypatch):
    class FakeLoader:
        def __init__(self, folder, glob):
            assert folder == "base"
            assert glob == "*.pdf"

        def load(self):
            return ["doc1", "doc2"]

    monkeypatch.setattr(create_db, "PyPDFDirectoryLoader", FakeLoader)

    documents = create_db.load_documents()
    assert documents == ["doc1", "doc2"]


def test_split_chunks(monkeypatch):
    class FakeSplitter:
        def __init__(self, **kwargs):
            assert kwargs["chunk_size"] == 2000
            assert kwargs["chunk_overlap"] == 500
            assert kwargs["length_function"] is len
            assert kwargs["add_start_index"] is True

        def split_documents(self, documents):
            assert len(documents) == 1
            return [
                FakeChunk("chunk1", {"source": r"base\DocA.pdf", "page": 0, "start_index": 10}),
                FakeChunk("chunk2", {"source": r"base\DocA.pdf", "page": 1, "start_index": 20}),
            ]

    monkeypatch.setattr(create_db, "RecursiveCharacterTextSplitter", FakeSplitter)

    chunks = create_db.split_chunks([FakeDoc("d", {"source": "base/DocA.pdf"})])
    assert len(chunks) == 2
    assert chunks[0].metadata["source_id"] == "base/doca.pdf"
    assert chunks[1].metadata["source_id"] == "base/doca.pdf"


def test_vectorize_chunks(monkeypatch, capsys):
    class FakeDb:
        def __init__(self):
            self.get_calls = []
            self.delete_calls = []
            self.add_calls = []

        def get(self, where, include):
            self.get_calls.append((where, include))
            return {"ids": ["old-1", "old-2"]}

        def delete(self, ids):
            self.delete_calls.append(ids)

        def add_documents(self, documents, ids):
            self.add_calls.append((documents, ids))

    fake_embeddings = object()
    fake_db = FakeDb()

    monkeypatch.setattr(create_db, "Chroma", lambda **_kwargs: fake_db)
    monkeypatch.setattr(create_db, "OpenAIEmbeddings", lambda: fake_embeddings)

    chunks = [
        FakeChunk("chunk-A", {"source_id": "base/doc1.pdf", "page": 0, "start_index": 0}),
        FakeChunk("chunk-B", {"source_id": "base/doc1.pdf", "page": 1, "start_index": 50}),
    ]

    success = create_db.vectorize_chunks(chunks)

    assert success is True
    assert fake_db.get_calls == [({"source_id": "base/doc1.pdf"}, [])]
    assert fake_db.delete_calls == [["old-1", "old-2"]]
    assert len(fake_db.add_calls) == 1
    added_documents, added_ids = fake_db.add_calls[0]
    assert added_documents == chunks
    assert len(added_ids) == 2
    assert added_ids[0] != added_ids[1]
    assert all(len(i) == 64 for i in added_ids)
    output = capsys.readouterr().out
    assert "Vector database created" in output


def test_chunk_id_is_deterministic():
    chunk = FakeChunk(
        "same-content",
        {"source_id": "base/doc1.pdf", "page": 2, "start_index": 100},
    )
    first = create_db._chunk_id(chunk)
    second = create_db._chunk_id(chunk)
    assert first == second
