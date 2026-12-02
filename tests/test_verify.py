from contract_investigator.schemas import QuoteCheck
from contract_investigator.verify import locate_quote, verify_quotes

SOURCE = (
    "4.1 The initial term begins on the Effective Date.\n\n"
    "4.2 Thereafter, this Agreement shall automatically renew for successive\n"
    "twelve (12) month periods unless either party gives the other party's notice."
)


def test_exact_match_offsets():
    q = "shall automatically renew for successive"
    ev = locate_quote(q, SOURCE)
    assert ev.check == QuoteCheck.EXACT
    assert SOURCE[ev.start:ev.end] == q


def test_whitespace_and_curly_quotes_normalized():
    q = "renew for successive twelve (12) month periods unless either party gives the other party’s notice"
    ev = locate_quote(q, SOURCE)
    assert ev.check == QuoteCheck.NORMALIZED
    assert SOURCE[ev.start:ev.end].startswith("renew for successive")
    assert SOURCE[ev.start:ev.end].endswith("party's notice")


def test_ellipsis_pieces_must_appear_in_order():
    assert locate_quote("The initial term ... twelve (12) month periods", SOURCE).check == QuoteCheck.NORMALIZED
    assert locate_quote("twelve (12) month periods ... The initial term", SOURCE).check == QuoteCheck.NOT_FOUND


def test_fabricated_and_paraphrased_quotes_rejected():
    results = verify_quotes(["This Agreement renews every year.", "", "shall not renew"], SOURCE)
    assert [e.check for e in results] == [QuoteCheck.NOT_FOUND] * 3
