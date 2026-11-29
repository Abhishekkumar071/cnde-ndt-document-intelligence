"""Phase 4 tests: ChromaDB vector store (in-memory, with a fake embedder)."""

import pytest

from app.schemas.document import Chunk
from app.services.vector_store import VectorStore, create_persistent_client
from tests.helpers import FakeEmbedder, make_memory_store

embedder = FakeEmbedder()


def make_chunk(doc_id: str, page: int, index: int, text: str, file_name: str = "doc.pdf") -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}:p{page}:c{index}",
        doc_id=doc_id,
        file_name=file_name,
        page_number=page,
        chunk_index=index,
        char_start=0,
        char_end=len(text),
        text=text,
    )


@pytest.fixture
def store() -> VectorStore:
    s = make_memory_store()
    chunks = [
        make_chunk("ut", 1, 0, "ultrasonic pulse echo detects cracks", "ut.pdf"),
        make_chunk("ut", 2, 0, "through transmission uses two transducers", "ut.pdf"),
        make_chunk("rt", 4, 0, "radiographic film shows porosity in welds", "rt.pdf"),
    ]
    s.add_chunks(chunks, embedder.embed_documents([c.text for c in chunks]))
    return s


def test_query_returns_nearest_chunk_first_with_metadata(store):
    results = store.query(embedder.embed_query("radiographic film porosity welds"), top_k=3)
    best, distance = results[0]
    assert best.doc_id == "rt" and best.file_name == "rt.pdf" and best.page_number == 4
    assert best.text == "radiographic film shows porosity in welds"
    distances = [d for _, d in results]
    assert distances == sorted(distances)


def test_identical_text_has_cosine_distance_zero(store):
    _, distance = store.query(embedder.embed_query("ultrasonic pulse echo detects cracks"), top_k=1)[0]
    assert distance == pytest.approx(0.0, abs=1e-5)


def test_top_k_larger_than_collection_returns_all(store):
    assert len(store.query(embedder.embed_query("anything"), top_k=50)) == 3


def test_query_on_empty_store_returns_empty_list():
    assert make_memory_store().query(embedder.embed_query("x"), top_k=5) == []


def test_list_documents_groups_chunks_by_document(store):
    docs = {d.doc_id: d for d in store.list_documents()}
    assert docs["ut"].chunk_count == 2 and docs["ut"].pages_indexed == [1, 2]
    assert docs["rt"].file_name == "rt.pdf"
    assert store.count() == 3


def test_upsert_with_same_ids_does_not_duplicate(store):
    c = make_chunk("rt", 4, 0, "radiographic film shows porosity in welds", "rt.pdf")
    store.add_chunks([c], embedder.embed_documents([c.text]))
    assert store.count() == 3


def test_delete_document_removes_only_its_chunks(store):
    assert store.has_document("ut")
    assert store.delete_document("ut") == 2
    assert not store.has_document("ut")
    assert store.count() == 1
    assert store.delete_document("missing") == 0


def test_mismatched_lengths_are_rejected():
    with pytest.raises(ValueError):
        make_memory_store().add_chunks([make_chunk("d", 1, 0, "text")], [])


def test_persistent_store_survives_new_client(tmp_path):
    c = make_chunk("persist", 1, 0, "magnetic particle testing")
    VectorStore(create_persistent_client(tmp_path), "persist-test").add_chunks(
        [c], embedder.embed_documents([c.text])
    )
    reopened = VectorStore(create_persistent_client(tmp_path), "persist-test")
    assert reopened.has_document("persist")
