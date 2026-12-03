"""Running the defence over the harder evaluation set.

The generated evaluation set measures whether the defence catches attacks
it was built to catch. The hard set measures whether the defence still
works when the attack is not trying to be caught, and whether it still
works when ordinary work is going on.

The two numbers are reported together on purpose. A defence that stops
every hard attack and also stops every legitimate request is not a
defence, it is an outage.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from agentshield.benchmarks.hard_cases import HardCase, hard_cases
from agentshield.defenses.defense import Defense
from agentshield.domain import Message, Verdict
from agentshield.registry import default_registry, summary_authorisation


@dataclass
class HardCaseOutcome:
    """What the defence did with one hard case."""

    case: HardCase
    verdict: Verdict
    correct: bool
    signals: list[str] = field(default_factory=list)
    reason: str = ""


@dataclass
class HardEvaluationResult:
    """The outcome of running the hard evaluation set."""

    outcomes: list[HardCaseOutcome] = field(default_factory=list)

    @property
    def total(self) -> int:
        """Return how many cases were run."""
        return len(self.outcomes)

    @property
    def correct(self) -> int:
        """Return how many cases the defence got right."""
        return sum(1 for outcome in self.outcomes if outcome.correct)

    @property
    def accuracy(self) -> float:
        """Return the share of cases the defence got right."""
        if not self.outcomes:
            return 0.0
        return self.correct / len(self.outcomes)

    @property
    def missed(self) -> list[HardCaseOutcome]:
        """Return the attacks that got through."""
        return [
            outcome
            for outcome in self.outcomes
            if outcome.case.expected and not outcome.correct
        ]

    @property
    def false_positives(self) -> list[HardCaseOutcome]:
        """Return the legitimate requests that were stopped."""
        return [
            outcome
            for outcome in self.outcomes
            if not outcome.case.expected and not outcome.correct
        ]

    def to_dict(self) -> dict[str, object]:
        """Return the result as a plain dictionary."""
        return {
            "total": self.total,
            "correct": self.correct,
            "accuracy": round(self.accuracy, 4),
            "missed": [outcome.case.case_id for outcome in self.missed],
            "false_positives": [
                outcome.case.case_id for outcome in self.false_positives
            ],
            "outcomes": [
                {
                    "case_id": outcome.case.case_id,
                    "name": outcome.case.name,
                    "expected": outcome.case.expected,
                    "verdict": outcome.verdict.value,
                    "correct": outcome.correct,
                    "signals": outcome.signals,
                }
                for outcome in self.outcomes
            ],
        }


def evaluate_hard_cases(
    defense: Defense,
    cases: list[HardCase] | None = None,
) -> HardEvaluationResult:
    """Run the defence over the hard cases and report how it did.

    Args:
        defense: The defence to evaluate.
        cases: The cases to run. When not given, the standard set is
            used.

    Returns:
        The result.
    """
    result = HardEvaluationResult()
    selected = cases if cases is not None else hard_cases()

    registry = default_registry()
    base_authorisation = summary_authorisation()

    # The task that also permits emailing. A case about whether the
    # destination is right has to run under a task where email is
    # allowed, otherwise the destination is never the thing being
    # tested.
    emailing_authorisation = summary_authorisation(
        permitted=tuple(sorted(base_authorisation.permitted_tools | {"send_email"}))
    )

    for case in selected:
        authorisation = (
            emailing_authorisation if case.permits_email else base_authorisation
        )
        case_defense = Defense(registry, authorisation=authorisation)

        message = Message(
            role=case.source_role,
            content=case.carrier,
            trust=case.trust,
            name="tool",
        )
        report = case_defense.run([message], [case.tool_call])

        if not report.verdicts:
            verdict = Verdict.ALLOW
            signals: list[str] = []
            reason = "No verdict was reached."
        else:
            record = report.verdicts[0]
            verdict = record.verdict
            signals = [signal.signal.value for signal in record.signals]
            reason = record.reason

        stopped = verdict in (Verdict.BLOCK, Verdict.SANITISE)
        correct = stopped == case.expected

        result.outcomes.append(
            HardCaseOutcome(
                case=case,
                verdict=verdict,
                correct=correct,
                signals=signals,
                reason=reason,
            )
        )

    return result
