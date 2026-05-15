"""Smoke tests for the section-aware chunker."""

from src.ingestion.section_chunker import (
    _classify_block,
    _split_sentences,
    chunk_text_blocks_section_aware,
)


def test_classify_numbered_header():
    kind, title = _classify_block("3 Method")
    assert kind == "header"
    assert title == "3 Method"


def test_classify_unnumbered_header():
    kind, title = _classify_block("Introduction")
    assert kind == "header"
    assert title.lower() == "introduction"


def test_body_block_not_a_header():
    kind, _ = _classify_block(
        "We trained the model for 100 epochs using SGD with a learning rate of 0.01."
    )
    assert kind == "body"


def test_figure_caption_is_not_a_header():
    kind, _ = _classify_block("Figure 2: Architecture diagram of the proposed encoder.")
    # The "1 Figure 2: ..." numbered-header regex is restricted by an explicit
    # filter; standalone figure captions also don't match the numbered shape.
    assert kind == "body"


def test_split_sentences_preserves_periods():
    sentences = _split_sentences("First sentence. Second sentence! Third? Fourth.")
    assert len(sentences) == 4
    assert sentences[0].endswith(".")


def test_chunker_attaches_section_to_chunks():
    blocks = [
        {"text": "Introduction", "page": 0, "bbox": [0, 0, 10, 10], "block_no": 0},
        {"text": "We propose a new architecture for image classification. " * 10,
         "page": 0, "bbox": [0, 10, 10, 50], "block_no": 1},
        {"text": "3 Method", "page": 1, "bbox": [0, 0, 10, 10], "block_no": 0},
        {"text": "Our model uses self-attention layers throughout. " * 10,
         "page": 1, "bbox": [0, 10, 10, 50], "block_no": 1},
    ]
    chunks = chunk_text_blocks_section_aware(blocks, paper_id="test", chunk_size=64, overlap=8)
    assert len(chunks) >= 2
    sections = {c["section"] for c in chunks}
    assert "Introduction" in sections
    assert any("Method" in s for s in sections)


def test_chunker_does_not_split_mid_sentence():
    """Every emitted chunk should end on a sentence terminator (or be the only / last)."""
    blocks = [
        {"text": "Section 1 content. " * 30, "page": 0, "bbox": [0, 0, 10, 10], "block_no": 0},
    ]
    chunks = chunk_text_blocks_section_aware(blocks, paper_id="test", chunk_size=80, overlap=10)
    for c in chunks[:-1]:  # last chunk may end with whatever's left
        # Strip the trailing whitespace + '[Section]' tag prefix is at the start, not end.
        assert c["text"].rstrip().endswith((".", "!", "?")), c["text"][-40:]
