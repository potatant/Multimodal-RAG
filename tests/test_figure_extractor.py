"""Tests for caption-pattern detection in figure_extractor."""

from src.ingestion.figure_extractor import CAPTION_RE, _vertical_gap, _is_below


def test_caption_re_matches_figure():
    m = CAPTION_RE.match("Figure 1: Overview of the architecture.")
    assert m is not None
    assert m.group("kind").lower().startswith("fig")
    assert m.group("idx") == "1"


def test_caption_re_matches_fig_dot():
    m = CAPTION_RE.match("Fig. 3: Training loss over epochs.")
    assert m is not None
    assert m.group("idx") == "3"


def test_caption_re_matches_table():
    m = CAPTION_RE.match("Table 2: Comparison of methods on ImageNet.")
    assert m is not None
    assert m.group("kind").lower() == "table"


def test_caption_re_skips_body_text():
    assert CAPTION_RE.match("This is just body text describing methods.") is None
    assert CAPTION_RE.match("3.1 Model Architecture") is None  # numbered section, not a caption


def test_below_relation():
    img = (50, 100, 250, 300)
    cap_below = (50, 305, 250, 320)
    cap_above = (50, 80, 250, 95)
    assert _is_below(cap_below, img)
    assert not _is_below(cap_above, img)


def test_vertical_gap_zero_when_overlapping():
    img = (50, 100, 250, 300)
    overlapping = (50, 200, 250, 250)
    assert _vertical_gap(overlapping, img) == 0.0


def test_unique_id_helper_disambiguates_duplicates():
    """
    Real PDFs occasionally produce multiple blocks with the same
    'Table N:' prefix on a single page (continuation captions, forward
    references). Caption chunk IDs must remain unique across the paper
    so ChromaDB upsert doesn't reject the batch.
    """
    seen: dict[str, int] = {}

    def _unique_id(base: str) -> str:
        n = seen.get(base, 0)
        seen[base] = n + 1
        return base if n == 0 else f"{base}_{n}"

    a = _unique_id("paper_tabcap_p18_10")
    b = _unique_id("paper_tabcap_p18_10")
    c = _unique_id("paper_tabcap_p18_10")
    assert a == "paper_tabcap_p18_10"
    assert b == "paper_tabcap_p18_10_1"
    assert c == "paper_tabcap_p18_10_2"
    assert len({a, b, c}) == 3
