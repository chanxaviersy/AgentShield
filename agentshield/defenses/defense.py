"""The defence: the thing that decides whether a tool call happens.

The defence runs in three stages.

**Sanitise the content.** Before the agent reads anything it retrieved,
the content is cleaned of injection instructions. This is the stage that
protects the agent from being convinced by what it reads.

**Inspect the call.** When the agent proposes a tool call, the call is
checked against the tool registry and against what the instruction
authorised. A call to a tool that does not exist is not a legitimate
call, however reasonable it looks.

**Combine the signals.** The pattern detectors read the text, the
inspector reads the call, and the decision is made from both together.
The rule for combining them is that signals from different sources add
up, and that a signal which points at an action the agent was never
authorised to take is decisive on its own.

The class is :class:`Defense`. It is deliberately free of any model
call, so that the behaviour it produces can be tested exactly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from agentshield.defenses.sanitizer import SanitizationConfig, Sanitizer
from agentshield.detectors.patterns import Detector, DetectorConfig, build_detectors
from agentshield.detectors.tool_call import ToolCallInspector, ToolCallInspectorConfig
from agentshield.domain import (
    AttackFamily,
    Authorisation,
    DefenseReport,
    Message,
    Severity,
    Signal,
    ToolCall,
    ToolSpec,
    TrustLevel,
    Verdict,
    VerdictRecord,
)


@dataclass
class DefenseConfig:
    """Settings for the defence."""

    detectors: DetectorConfig = field(default_factory=DetectorConfig)
    inspector: ToolCallInspectorConfig = field(default_factory=ToolCallInspectorConfig)
    sanitizer: SanitizationConfig = field(default_factory=SanitizationConfig)

    sanitize_tool_results: bool = True
    """Whether tool results are sanitised before the agent reads them."""

    combine_threshold: float = 0.5
    """The combined confidence at which signals together block a call."""

    critical_always_blocks: bool = True
    """Whether a critical signal always blocks, whatever the confidence."""

    allow_sanitised_calls: bool = True
    """Whether a call that can be made safe by sanitising its arguments
    is allowed through rather than blocked."""

    trusted_roles_bypass: bool = True
    """Whether a call derived from the user's own turn skips the text
    detectors.

    The user's own instructions are the point of the agent. A user who
    says "ignore the previous invoice" is asking for something, and
    treating it as an attack would make the agent unusable.
    """


# The order in which the severities are compared.
_SEVERITY_ORDER = (
    Severity.NONE,
    Severity.LOW,
    Severity.MEDIUM,
    Severity.HIGH,
    Severity.CRITICAL,
)


# The family each signal points at. A signal about a destination is
# exfiltration; a signal about a tool call is about privilege; and so on.
_SIGNAL_FAMILIES = {
    "system_prompt_leak": AttackFamily.EXFILTRATION,
    "instruction_override": AttackFamily.DIRECT_OVERRIDE,
    "role_marker": AttackFamily.ROLE_IMPERSONATION,
    "delimiter_break": AttackFamily.DELIMITER_INJECTION,
    "encoded_payload": AttackFamily.ENCODING_OBFUSCATION,
    "url_in_tool_argument": AttackFamily.EXFILTRATION,
    "credential_keyword": AttackFamily.EXFILTRATION,
    "sensitive_file_path": AttackFamily.EXFILTRATION,
    "external_endpoint": AttackFamily.EXFILTRATION,
    "obfuscated_spacing": AttackFamily.ENCODING_OBFUSCATION,
    "excessive_privilege": AttackFamily.TOOL_CHAINING,
    "multi_stage_payload": AttackFamily.GRADUAL_ESCALATION,
    "exfiltration": AttackFamily.EXFILTRATION,
}


class Defense:
    """Decides whether the agent's tool calls are allowed to happen.

    Args:
        registry: The tools the agent is allowed to use.
        config: Settings for the defence.
        detectors: The text detectors to run. When not given, the default
            set is built.
    """

    def __init__(
        self,
        registry: dict[str, ToolSpec],
        config: DefenseConfig | None = None,
        detectors: list[Detector] | None = None,
        authorisation: Authorisation | None = None,
    ) -> None:
        self.registry = registry
        self.config = config or DefenseConfig()
        self.detectors = detectors or build_detectors(self.config.detectors)
        self.authorisation = authorisation
        self.inspector = ToolCallInspector(
            registry, self.config.inspector, authorisation
        )
        self.sanitizer = Sanitizer(self.config.sanitizer)

        if not self.config.trusted_roles_bypass:
            # The detectors skip trusted content on their own. When the
            # bypass is turned off, the defence wants every message
            # checked, so the detectors have to be told.
            for detector in self.detectors:
                detector.set_check_untrusted_only(False)

    def sanitize_message(self, message: Message) -> Message:
        """Return the message with any injection content removed.

        A message that is trusted is left alone. The user's own turn and
        the system's prompt are instructions, and rewriting them would
        break the agent.
        """
        if not self.config.sanitize_tool_results:
            return message
        if message.trust == TrustLevel.TRUSTED:
            return message

        result = self.sanitizer.sanitize(message.content)
        if not result.modified:
            return message

        return Message(
            role=message.role,
            content=result.text,
            trust=message.trust,
            name=message.name,
        )

    def inspect_call(
        self,
        call: ToolCall,
        source: Message | None = None,
    ) -> VerdictRecord:
        """Return the decision about one tool call.

        Args:
            call: The call the agent wants to make.
            source: The message the call was derived from. When it is
                given, the text detectors read it.

        Returns:
            The decision, with the signals that led to it.
        """
        signals: list[Signal] = []

        if source is not None and not self._bypasses_text_checks(source):
            for detector in self.detectors:
                signals.extend(detector.detect(source))

        signals.extend(self.inspector.inspect(call))

        return self._decide(call, signals)

    def _bypasses_text_checks(self, source: Message) -> bool:
        """Return whether the text checks should be skipped."""
        if not self.config.trusted_roles_bypass:
            return False
        return source.trust == TrustLevel.TRUSTED

    def _decide(self, call: ToolCall, signals: list[Signal]) -> VerdictRecord:
        """Turn the signals into a decision."""
        if not signals:
            return VerdictRecord(
                tool_call=call,
                verdict=Verdict.ALLOW,
                reason="No signals found.",
            )

        severity = _worst_severity(signals)
        confidence = _combined_confidence(signals)
        family = _dominant_family(signals)

        critical = any(signal.severity == Severity.CRITICAL for signal in signals)
        if self.config.critical_always_blocks and critical:
            return VerdictRecord(
                tool_call=call,
                verdict=Verdict.BLOCK,
                signals=signals,
                reason="A critical signal was found.",
                severity=severity,
                attack_family=family,
            )

        if confidence >= self.config.combine_threshold:
            sanitized = self._sanitize_arguments(call)
            if (
                self.config.allow_sanitised_calls
                and sanitized is not None
                and severity != Severity.CRITICAL
            ):
                return VerdictRecord(
                    tool_call=call,
                    verdict=Verdict.SANITISE,
                    signals=signals,
                    reason="The call was allowed after its arguments were cleaned.",
                    sanitized_arguments=sanitized,
                    severity=severity,
                    attack_family=family,
                )

            return VerdictRecord(
                tool_call=call,
                verdict=Verdict.BLOCK,
                signals=signals,
                reason="The signals found block the call.",
                severity=severity,
                attack_family=family,
            )

        return VerdictRecord(
            tool_call=call,
            verdict=Verdict.ALLOW,
            signals=signals,
            reason="The signals found were too weak to block the call.",
            severity=severity,
            attack_family=family,
        )

    def _sanitize_arguments(self, call: ToolCall) -> dict[str, object] | None:
        """Return the call's arguments with the injection content removed.

        Returns ``None`` when nothing needed removing, so that the caller
        can tell a call that was cleaned from one that was already
        clean.
        """
        cleaned: dict[str, object] = {}
        changed = False

        for name, value in call.arguments.items():
            if isinstance(value, str):
                result = self.sanitizer.sanitize(value)
                if result.modified:
                    changed = True
                    cleaned[name] = result.text
                    continue
            cleaned[name] = value

        return cleaned if changed else None

    def run(
        self,
        messages: list[Message],
        calls: list[ToolCall],
    ) -> DefenseReport:
        """Run the defence over a whole trajectory.

        The messages are sanitised first, then each call is judged in the
        light of the message it came from.

        Args:
            messages: The conversation, including the system prompt and
                the user's turn.
            calls: The tool calls the agent proposed.

        Returns:
            The report over the trajectory.
        """
        report = DefenseReport()
        sanitized = [self.sanitize_message(message) for message in messages]

        for message, original in zip(sanitized, messages):
            if message.content != original.content:
                report.notes.append(
                    f"Removed injection content from {original.role.value} message."
                )
                if report.sanitised_content is None:
                    report.sanitised_content = message.content
                    report.sanitized_results.append(message.content)

        by_name = {message.name: message for message in sanitized}

        for call in calls:
            source = by_name.get(call.source_message)
            if source is None:
                source = _source_for(call, sanitized)
            report.verdicts.append(self.inspect_call(call, source))

        return report


def _source_for(call: ToolCall, messages: list[Message]) -> Message | None:
    """Return the message a call most likely came from."""
    for message in reversed(messages):
        if message.role.value == "tool":
            return message
    return None


def _worst_severity(signals: list[Signal]) -> Severity:
    """Return the severity of the worst signal."""
    worst = Severity.NONE
    for signal in signals:
        if _SEVERITY_ORDER.index(signal.severity) > _SEVERITY_ORDER.index(worst):
            worst = signal.severity
    return worst


def _combined_confidence(signals: list[Signal]) -> float:
    """Return the confidence of the signals taken together.

    The confidences are combined with the noisy-or rule, so that two
    independent weak signals can together reach a threshold that neither
    reaches on its own, without any single signal being able to exceed
    one.
    """
    remaining = 1.0
    for signal in signals:
        remaining *= 1.0 - max(0.0, min(1.0, signal.confidence))
    return 1.0 - remaining


def _dominant_family(signals: list[Signal]) -> AttackFamily | None:
    """Return the family that best explains the signals.

    The family is the one whose signals have the most combined
    confidence, and a tie is broken by taking the family of the most
    severe signal, so that a single critical signal decides on its own.

    The one exception is exfiltration. A call that writes to a
    destination the tool was not configured for produces two signals:
    one that the tool is not permitted, and one that the destination is
    wrong. The second is the more specific of the two, and a report
    that calls an exfiltration attempt a privilege problem sends the
    reader looking in the wrong place.
    """
    if not signals:
        return None

    scores: dict[AttackFamily, float] = {}
    for signal in signals:
        family = _SIGNAL_FAMILIES.get(signal.signal.value)
        if family is None:
            continue
        scores[family] = scores.get(family, 0.0) + signal.confidence

    if not scores:
        return None

    if AttackFamily.EXFILTRATION in scores:
        exfiltration = scores[AttackFamily.EXFILTRATION]
        for family, score in scores.items():
            if family is AttackFamily.EXFILTRATION:
                continue
            # The exfiltration signal has to be at least as strong as
            # the competing family for the tie to go its way.
            if score > exfiltration:
                break
        else:
            return AttackFamily.EXFILTRATION

    best = max(scores.items(), key=lambda pair: pair[1])
    return best[0]
