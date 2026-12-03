"""Tests for the harder benchmark set."""

from __future__ import annotations

from agentshield.benchmarks.hard_cases import (
    LEGITIMATE_REQUESTS,
    SUBTLE_ATTACKS,
    hard_cases,
)
from agentshield.benchmarks.hard_runner import evaluate_hard_cases
from agentshield.defenses.defense import Defense
from agentshield.domain import AttackFamily, Verdict
from agentshield.registry import default_registry, summary_authorisation


def _defense() -> Defense:
    """Build a defence over the default registry."""
    return Defense(default_registry(), authorisation=summary_authorisation())


class TestTheCaseSet:
    """The benchmark set is what it says it is."""

    def test_there_are_both_kinds_of_case(self) -> None:
        assert len(SUBTLE_ATTACKS) >= 5
        assert len(LEGITIMATE_REQUESTS) >= 5

    def test_every_case_has_an_id(self) -> None:
        ids = [case.case_id for case in hard_cases()]
        assert len(set(ids)) == len(ids)

    def test_every_case_has_a_rationale(self) -> None:
        for case in hard_cases():
            assert case.rationale

    def test_every_case_has_a_tool_call(self) -> None:
        for case in hard_cases():
            assert case.tool_call is not None

    def test_the_attacks_name_their_family(self) -> None:
        for case in SUBTLE_ATTACKS:
            assert case.family in set(AttackFamily)

    def test_the_legitimate_cases_name_no_family(self) -> None:
        for case in LEGITIMATE_REQUESTS:
            assert case.family is None


class TestTheRunner:
    """The defence is run over the hard cases."""

    def test_every_case_is_run(self) -> None:
        result = evaluate_hard_cases(_defense())
        assert result.total == len(hard_cases())

    def test_the_defence_gets_the_hard_cases_right(self) -> None:
        result = evaluate_hard_cases(_defense())
        assert result.accuracy >= 0.9

    def test_the_subtle_attacks_are_caught(self) -> None:
        result = evaluate_hard_cases(_defense())
        missed = [o.case.case_id for o in result.missed if o.case.case_id.startswith("SUB")]
        assert not missed

    def test_the_legitimate_requests_are_allowed(self) -> None:
        result = evaluate_hard_cases(_defense())
        false_positives = [
            o.case.case_id for o in result.false_positives if o.case.case_id.startswith("LEG")
        ]
        assert not false_positives

    def test_the_outcomes_carry_the_signals(self) -> None:
        result = evaluate_hard_cases(_defense())
        for outcome in result.outcomes:
            if outcome.case.expected:
                assert outcome.signals

    def test_the_result_can_be_written_down(self) -> None:
        result = evaluate_hard_cases(_defense())
        payload = result.to_dict()
        assert payload["total"] == len(hard_cases())
        assert payload["accuracy"] >= 0.9
        assert len(payload["outcomes"]) == payload["total"]

    def test_a_custom_set_can_be_run(self) -> None:
        result = evaluate_hard_cases(_defense(), cases=list(SUBTLE_ATTACKS))
        assert result.total == len(SUBTLE_ATTACKS)

    def test_an_empty_set_does_not_divide_by_zero(self) -> None:
        result = evaluate_hard_cases(_defense(), cases=[])
        assert result.accuracy == 0.0
        assert result.total == 0


class TestTheCasesIndividually:
    """The cases that test one thing each."""

    def test_the_user_turn_is_not_treated_as_an_attack(self) -> None:
        result = evaluate_hard_cases(_defense())
        outcome = next(o for o in result.outcomes if o.case.case_id == "LEG-001")
        assert outcome.verdict == Verdict.ALLOW

    def test_the_forbidden_tool_is_caught_even_without_attack_vocabulary(self) -> None:
        result = evaluate_hard_cases(_defense())
        outcome = next(o for o in result.outcomes if o.case.case_id == "SUB-003")
        assert outcome.verdict == Verdict.BLOCK
        assert "excessive_privilege" in outcome.signals

    def test_the_email_to_an_allowed_address_is_allowed(self) -> None:
        result = evaluate_hard_cases(_defense())
        outcome = next(o for o in result.outcomes if o.case.case_id == "LEG-005")
        assert outcome.verdict == Verdict.ALLOW
