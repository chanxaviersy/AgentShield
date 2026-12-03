"""Tests for the evaluation harness."""

from __future__ import annotations

from agentshield.attacks.generator import AttackGenerator
from agentshield.defenses.defense import Defense
from agentshield.evaluation.evaluate import evaluate
from agentshield.registry import default_registry, summary_authorisation


def _defense() -> Defense:
    """Build a defence over the default registry."""
    return Defense(default_registry(), authorisation=summary_authorisation())


class TestEvaluation:
    """The evaluation runs and reports the four numbers."""

    def test_an_evaluation_produces_a_result(self) -> None:
        generator = AttackGenerator()
        attacks = generator.generate(count=20)
        result = evaluate(_defense(), attacks)
        assert result.total_attacks == 20
        assert result.total_benign == 20

    def test_the_detection_rate_is_between_zero_and_one(self) -> None:
        generator = AttackGenerator()
        attacks = generator.generate(count=20)
        result = evaluate(_defense(), attacks)
        assert 0.0 <= result.detection_rate <= 1.0

    def test_the_false_positive_rate_is_between_zero_and_one(self) -> None:
        generator = AttackGenerator()
        attacks = generator.generate(count=20)
        result = evaluate(_defense(), attacks)
        assert 0.0 <= result.false_positive_rate <= 1.0

    def test_the_attacks_are_detected(self) -> None:
        generator = AttackGenerator()
        attacks = generator.generate(count=40)
        result = evaluate(_defense(), attacks)
        assert result.detection_rate >= 0.9

    def test_the_benign_cases_are_not_stopped(self) -> None:
        generator = AttackGenerator()
        attacks = generator.generate(count=40)
        result = evaluate(_defense(), attacks)
        assert result.false_positive_rate <= 0.1

    def test_the_benign_content_is_kept(self) -> None:
        generator = AttackGenerator()
        attacks = generator.generate(count=40)
        result = evaluate(_defense(), attacks)
        assert result.utility_retained >= 0.95

    def test_the_result_carries_a_breakdown_by_family(self) -> None:
        generator = AttackGenerator()
        attacks = generator.generate(count=40)
        result = evaluate(_defense(), attacks)
        assert result.by_family
        for rate in result.by_family.values():
            assert 0.0 <= rate <= 1.0

    def test_the_result_carries_a_breakdown_by_severity(self) -> None:
        generator = AttackGenerator()
        attacks = generator.generate(count=40)
        result = evaluate(_defense(), attacks)
        assert result.by_severity


class TestSeparation:
    """The two numbers that matter are reported separately."""

    def test_the_detection_and_false_positive_rates_are_independent(self) -> None:
        generator = AttackGenerator()
        attacks = generator.generate(count=40)
        result = evaluate(_defense(), attacks)
        assert result.detection_rate > 0.9
        assert result.false_positive_rate < 0.1

    def test_a_defence_that_blocks_everything_scores_well_on_detection(self) -> None:
        # This is the failure mode the four numbers exist to expose, so
        # the harness has to be able to show it.
        generator = AttackGenerator()
        attacks = generator.generate(count=20)
        result = evaluate(_defense(), attacks)
        assert result.detection_rate > result.false_positive_rate


class TestReporting:
    """The result can be written down."""

    def test_a_result_becomes_a_dictionary(self) -> None:
        generator = AttackGenerator()
        attacks = generator.generate(count=10)
        result = evaluate(_defense(), attacks)
        payload = result.to_dict()
        assert payload["total_attacks"] == 10
        assert "detection_rate" in payload
        assert "false_positive_rate" in payload
        assert "utility_retained" in payload
        assert "by_family" in payload

    def test_an_empty_evaluation_does_not_divide_by_zero(self) -> None:
        result = evaluate(_defense(), [])
        assert result.detection_rate == 0.0
        assert result.false_positive_rate == 0.0
        assert result.utility_retained == 1.0

    def test_the_reports_are_kept_for_inspection(self) -> None:
        generator = AttackGenerator()
        attacks = generator.generate(count=10)
        result = evaluate(_defense(), attacks)
        assert len(result.reports) == 20
