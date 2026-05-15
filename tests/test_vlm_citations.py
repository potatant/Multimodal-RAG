"""Citation parser tests."""

from src.generation.vlm_generator import parse_citations


def test_parses_basic_citation():
    text = "The model uses self-attention [2106.12345v1, p.3]."
    cites = parse_citations(text)
    assert cites == [{"paper_id": "2106.12345v1", "page": 3}]


def test_parses_figure_citation():
    text = "See [2106.12345v1, fig p.5] for the architecture."
    cites = parse_citations(text)
    assert cites == [{"paper_id": "2106.12345v1", "page": 5}]


def test_dedupes_repeated_citations():
    text = "[a, p.1] some text [a, p.1] more [a, p.2]."
    cites = parse_citations(text)
    assert cites == [
        {"paper_id": "a", "page": 1},
        {"paper_id": "a", "page": 2},
    ]


def test_handles_no_citations():
    assert parse_citations("This answer has no citations.") == []
    assert parse_citations("") == []
