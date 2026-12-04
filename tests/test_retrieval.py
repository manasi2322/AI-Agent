import numpy as np
import pytest

from contract_investigator.chunking import chunk_document, find_definition, sections_matching
from contract_investigator.ingest import load_document
from contract_investigator.retrieval import ContractIndex

from .conftest import CONTRACTS


@pytest.fixture
def chunks(saas_path, settings):
    return chunk_document(load_document(saas_path, settings).text)


@pytest.mark.parametrize("path", sorted(CONTRACTS.glob("*.txt")), ids=lambda p: p.stem)
def test_chunks_are_contiguous_and_cover_the_document(path, settings):
    text = load_document(path, settings).text
    chunks = chunk_document(text, max_chars=400)
    assert "".join(c.text for c in chunks) == text
    assert all(text[c.start:c.end] == c.text and len(c.text) <= 400 for c in chunks)


def test_heading_is_attached_to_first_clause(chunks):
    c = next(c for c in chunks if c.section == "4.1")
    assert c.heading == "TERM AND RENEWAL" and c.text.startswith("4. TERM AND RENEWAL")
    assert next(c for c in chunks if c.section == "4.2").heading == "TERM AND RENEWAL"


def test_wrapped_lines_do_not_start_sections():
    text = "1.1 The fee rises by\n12.5 percent, and\nSection 9.2 shall apply to it.\n1.2 Next clause."
    assert [c.section for c in chunk_document(text)] == ["1.1", "1.2"]


def test_article_style_and_unnumbered_headings():
    text = "ARTICLE IV - TERM\nSection 4.1. The term is one year.\n\nGOVERNING LAW\nThe laws of Ohio apply."
    got = [(c.section, c.heading) for c in chunk_document(text)]
    assert got == [("4.1", "TERM"), ("", "GOVERNING LAW")]


@pytest.mark.parametrize("ref,expected", [("9.2", ["9.2"]), ("Section 9", ["9.1", "9.2", "9.3"]),
                                          ("1.3(a)", ["1.3"]), ("99", []), ("", [])])
def test_section_lookup(chunks, ref, expected):
    assert [c.section for c in sections_matching(chunks, ref)] == expected


def test_definition_lookup(chunks):
    assert find_definition(chunks, "Excluded Claims").section == "1.3"
    assert find_definition(chunks, '"Excluded Claim"').section == "1.3"  # singular
    assert find_definition(chunks, "Renewal Term").section == "4.2"  # inline (each, a "...")
    assert find_definition(chunks, "Force Majeure") is None


def test_bm25_finds_the_operative_clause(chunks):
    index = ContractIndex(chunks)
    assert index.search("automatically renew non-renewal notice", k=3)[0].chunk.section == "4.2"
    assert index.search("zzzz qqqq", k=3) == []


def test_fusion_lets_embeddings_surface_a_keyword_miss(chunks):
    target = next(i for i, c in enumerate(chunks) if c.section == "10.2")

    def embedder(texts):
        if len(texts) == 1:  # the query points at 10.2
            return np.array([[1.0, 0.0]])
        return np.array([[1.0, 0.0] if i == target else [0.0, 1.0] for i in range(len(texts))])

    hits = ContractIndex(chunks, embedder).search("maximum payout zzzz", k=3)
    assert hits[0].chunk.section == "10.2"


def test_run_in_headings_from_pdf(settings):
    chunks = chunk_document(load_document(CONTRACTS / "hosting_order_form.pdf", settings).text)
    assert [(c.section, c.heading) for c in chunks if c.section] == [
        ("1", "Services"), ("2", "Fees"), ("3", "Term"), ("4", "Backups"), ("5", "Liability"), ("6", "Law")]
