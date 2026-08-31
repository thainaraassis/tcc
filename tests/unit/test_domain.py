"""The domain vocabulary is the contract between the platform and the
experiments. These tests exist so that an accidental change to it breaks the
build."""

from rob.domain import (
    MIN_QUOTE_CHARS,
    Citation,
    DecisionState,
    Domain,
    Judgement,
    Match,
)


def test_there_are_exactly_seven_domains():
    assert len(Domain) == 7
    assert [d.value for d in Domain] == ["D1", "D2", "D3", "D4", "D5", "D6", "D7"]


def test_every_domain_has_a_label_and_a_bias():
    for d in Domain:
        assert d.label, f"{d} has no label"
        assert d.bias, f"{d} has no bias category"


def test_judgement_values_match_the_ground_truth():
    # The ground truth uses these labels; changing them breaks the comparison.
    assert {j.value for j in Judgement} == {"low", "high", "unclear"}


def test_labels_match_handbook_table_8_5_a():
    """Checked against the Cochrane Handbook 5.1.0, table 8.5.a.

    These came in wrong once from a secondary source: the reference project's
    README says "Selective outcome reporting", while the instrument says only
    "Selective reporting". This test exists so the correction is not lost.
    """
    assert Domain.D6.label == "Relato seletivo"
    assert Domain.D7.bias == "outro viés"
    assert Domain.D1.bias == Domain.D2.bias == "viés de seleção"


def test_unclear_is_a_judgement_not_missing_evidence():
    """`unclear` is a decision about the study; absent evidence is about the text.

    They are independent axes (RM-04): an `unclear` judgement can perfectly well
    come with located evidence — the passage showing that the study is silent.
    """
    citation = Citation(
        quote="The method of randomisation was not described by the authors.",
        start_char=100,
        end_char=160,
        page=3,
        match=Match.EXACT,
        similarity=1.0,
    )
    assert citation.evidence_located is True


def test_short_quote_does_not_count_as_evidence():
    """Short quotes match by chance in any clinical article."""
    citation = Citation(
        quote="randomly assigned",
        start_char=10,
        end_char=27,
        page=1,
        match=Match.EXACT,
        similarity=1.0,
    )
    assert len(citation.quote) < MIN_QUOTE_CHARS
    assert citation.evidence_located is False


def test_absent_match_is_never_evidence():
    citation = Citation(
        quote="x" * (MIN_QUOTE_CHARS + 10),
        start_char=None,
        end_char=None,
        page=None,
        match=Match.ABSENT,
        similarity=0.0,
    )
    assert citation.evidence_located is False


def test_draft_is_distinct_from_a_reviewed_state():
    """Saving a draft creates the row; that must not count as reviewed."""
    assert DecisionState.DRAFT not in {DecisionState.CONFIRMED, DecisionState.CHANGED}
