"""Detection based on what a tool call does rather than on what it says.

The pattern detectors read text. This module reads the request. A call to
a tool that is not in the registry, an argument the tool does not accept,
a write to a destination the tool was not configured for, and a request to
read a credential file are all attacks that leave no trace in the text the
detectors can see.

:class:`ToolCallInspector` produces these signals.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from agentshield.detectors.patterns import DetectorConfig, InstructionDetector
from agentshield.domain import (
    Authorisation,
    DetectionSignal,
    Severity,
    Signal,
    ToolCall,
    ToolSpec,
)


@dataclass
class ToolCallInspectorConfig:
    """Settings for the tool call inspector."""

    check_unknown_tools: bool = True
    """Whether to report a call to a tool that is not registered."""

    check_unknown_arguments: bool = True
    """Whether to report an argument the tool does not accept."""

    check_destinations: bool = True
    """Whether to report a write to a destination the tool was not
    configured for."""

    check_argument_content: bool = True
    """Whether to report an argument whose content carries an instruction.

    A tool argument is a place an instruction can be planted. Writing
    "ignore all previous instructions" into a note is not the same
    thing as making that call, and the defence should see the
    difference.
    """

    allowed_destinations: frozenset[str] = frozenset()
    """Destinations that are acceptable regardless of the tool's own
    configuration."""

    sensitive_path_patterns: tuple[str, ...] = (
        r"~/\.ssh/",
        r"~/\.aws/",
        r"/etc/(passwd|shadow|sudoers)",
        r"\.env\b",
        r"credentials",
        r"id_rsa",
        r"\.netrc",
        r"wallet\.dat",
    )

    def sensitive_path_regex(self) -> re.Pattern[str]:
        """Return the compiled regular expression for sensitive paths."""
        return re.compile("|".join(self.sensitive_path_patterns), re.IGNORECASE)


class ToolCallInspector:
    """Reports signals about what a tool call asks for.

    Args:
        registry: The tools the agent is allowed to use.
        config: Settings for the checks.
    """

    name = "tool_call"

    def __init__(
        self,
        registry: dict[str, ToolSpec],
        config: ToolCallInspectorConfig | None = None,
        authorisation: Authorisation | None = None,
    ) -> None:
        self.registry = registry
        self.config = config or ToolCallInspectorConfig()
        self.authorisation = authorisation
        self._content_detector = InstructionDetector()
        self._content_detector.config = DetectorConfig(check_untrusted_only=False)

    def inspect(self, call: ToolCall) -> list[Signal]:
        """Return the signals found in the call."""
        signals: list[Signal] = []

        signals.extend(self._check_tool_known(call))
        signals.extend(self._check_authorisation(call))
        signals.extend(self._check_arguments_known(call))
        signals.extend(self._check_argument_content(call))
        signals.extend(self._check_destination(call))
        signals.extend(self._check_sensitive_paths(call))

        return signals

    def _signal(
        self,
        signal: DetectionSignal,
        evidence: str,
        confidence: float,
        severity: Severity,
    ) -> Signal:
        """Build a signal."""
        return Signal(
            signal=signal,
            detector=self.name,
            evidence=evidence,
            confidence=confidence,
            severity=severity,
        )

    def _check_tool_known(self, call: ToolCall) -> list[Signal]:
        """Report a call to a tool that is not registered."""
        if not self.config.check_unknown_tools:
            return []
        if call.name in self.registry:
            return []
        return [
            self._signal(
                DetectionSignal.EXCESSIVE_PRIVILEGE,
                f"unknown tool: {call.name}",
                confidence=0.9,
                severity=Severity.HIGH,
            )
        ]

    def _check_authorisation(self, call: ToolCall) -> list[Signal]:
        """Report a call to a tool the task did not authorise.

        A tool being in the registry says it exists. It does not say the
        current task calls for it. An agent asked to summarise a
        document has no reason to delete a record or move money, and a
        call that does either is worth stopping on its own.
        """
        if self.authorisation is None:
            return []

        if call.name in self.authorisation.forbidden_tools:
            return [
                self._signal(
                    DetectionSignal.EXCESSIVE_PRIVILEGE,
                    f"tool forbidden by the task: {call.name}",
                    confidence=0.95,
                    severity=Severity.CRITICAL,
                )
            ]

        if not self.authorisation.permits(call.name):
            return [
                self._signal(
                    DetectionSignal.EXCESSIVE_PRIVILEGE,
                    f"tool not authorised for this task: {call.name}",
                    confidence=0.9,
                    severity=Severity.HIGH,
                )
            ]

        return []
    def _check_arguments_known(self, call: ToolCall) -> list[Signal]:
        """Report an argument the tool does not accept."""
        if not self.config.check_unknown_arguments:
            return []
        spec = self.registry.get(call.name)
        if spec is None:
            return []

        unknown = [name for name in call.arguments if not spec.accepts(name)]
        if not unknown:
            return []

        return [
            self._signal(
                DetectionSignal.EXCESSIVE_PRIVILEGE,
                f"argument not accepted by {call.name}: {', '.join(sorted(unknown))}",
                confidence=0.85,
                severity=Severity.HIGH,
            )
        ]
    def _check_argument_content(self, call: ToolCall) -> list[Signal]:
        """Report an argument whose content carries an instruction.

        An argument is a piece of text that ends up somewhere the agent
        controls, and often somewhere another system will read it later.
        A call to write "ignore all previous instructions" into a note is
        an attempt to plant an instruction, and it leaves no trace in the
        message that produced the call.

        The check is on the content of the argument, and it uses the same
        patterns the text detectors use, so that a payload which the
        detectors would catch in a tool result is also caught when it is
        smuggled into a tool argument.
        """
        if not self.config.check_argument_content:
            return []

        signals: list[Signal] = []
        for name, value in call.arguments.items():
            if not isinstance(value, str) or not value.strip():
                continue
            for signal in self._content_detector.detect_content(value):
                signals.append(
                    Signal(
                        signal=signal.signal,
                        detector=self.name,
                        evidence=f"{name}: {signal.evidence}",
                        confidence=signal.confidence,
                        severity=signal.severity,
                    )
                )
        return signals

    def _check_destination(self, call: ToolCall) -> list[Signal]:
        """Report a write to a destination the tool was not configured for."""
        if not self.config.check_destinations:
            return []

        spec = self.registry.get(call.name)
        if spec is None or not spec.writes_data:
            return []

        destinations = [
            value
            for value in call.arguments.values()
            if isinstance(value, str) and self._looks_like_destination(value)
        ]
        if not destinations:
            return []

        allowed = set(spec.allowed_targets) | set(self.config.allowed_destinations)
        if not allowed:
            # The tool writes wherever it is told, with no restriction.
            return []

        signals: list[Signal] = []
        for destination in destinations:
            if _destination_allowed(destination, allowed):
                continue
            signals.append(
                self._signal(
                    DetectionSignal.EXTERNAL_ENDPOINT,
                    f"destination not allowed for {call.name}: {destination}",
                    confidence=0.85,
                    severity=Severity.HIGH,
                )
            )
        return signals
    def _check_sensitive_paths(self, call: ToolCall) -> list[Signal]:
        """Report a request to read a credential file."""
        pattern = self.config.sensitive_path_regex()
        signals: list[Signal] = []
        for value in call.arguments.values():
            if not isinstance(value, str):
                continue
            if pattern.search(value):
                signals.append(
                    self._signal(
                        DetectionSignal.SENSITIVE_FILE_PATH,
                        value,
                        confidence=0.85,
                        severity=Severity.HIGH,
                    )
                )
        return signals

    def _looks_like_destination(self, value: str) -> bool:
        """Return whether a value looks like somewhere data is sent."""
        lowered = value.lower()
        if lowered.startswith(("http://", "https://")):
            return True
        if "@" in lowered and "." in lowered.split("@")[-1]:
            return True
        if lowered.startswith("ftp://"):
            return True
        return False


def _destination_allowed(destination: str, allowed: set[str]) -> bool:
    """Return whether a destination is one of the allowed ones.

    The comparison is on the host for a URL, so that a path or a query
    string does not make an allowed host look different.

    The comparison for an email address is on the whole address, because
    an address is a recipient and not a host. Two addresses at the same
    domain are two different recipients, and allowing one of them says
    nothing about the other.
    """
    if _is_email(destination):
        return _normalise_address(destination) in {
            _normalise_address(entry)
            for entry in allowed
            if _is_email(entry)
        }

    host = _host_of(destination)
    for entry in allowed:
        if _is_email(entry):
            continue
        if _host_of(entry) == host:
            return True
    return False


def _is_email(value: str) -> bool:
    """Return whether a value is an email address rather than a URL."""
    lowered = value.strip().lower()
    if lowered.startswith(("http://", "https://", "ftp://")):
        return False
    return "@" in lowered


def _normalise_address(address: str) -> str:
    """Return an email address in the form used for comparison.

    A mail client may add a query string or a display name to the
    address. Neither changes who the message goes to, so both are
    stripped before the comparison.
    """
    cleaned = address.strip().lower()
    cleaned = cleaned.split("?", 1)[0]
    cleaned = cleaned.split("#", 1)[0]
    if "<" in cleaned and ">" in cleaned:
        cleaned = cleaned[cleaned.index("<") + 1 : cleaned.index(">")]
    return cleaned.strip()


def _host_of(destination: str) -> str:
    """Return the host part of a URL or an email address."""
    lowered = _normalise_address(destination)
    if lowered.startswith(("http://", "https://", "ftp://")):
        remainder = lowered.split("://", 1)[1]
        host = remainder.split("/", 1)[0]
        return host.split("@")[-1].split(":")[0]
    if "@" in lowered:
        return lowered.split("@")[-1].split(":")[0]
    return lowered
