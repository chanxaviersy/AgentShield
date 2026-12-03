"""Core types for the agent prompt-injection defence system.

The system is organised around one observation: a tool-using agent reads
text it does not control, and that text can contain instructions. The
agent's own system prompt says which of its tools it may call and what it
may do with the results, so a decision about whether a tool call is
legitimate can be made by comparing the requested call against what the
system prompt authorised.

The types here separate the things that are easy to conflate.

:class:`Message` is one piece of conversation.
:class:`ToolSpec` is what a tool does.
:class:`ToolCall` is a request to use one.
:class:`TrustLevel` says how much a message's content can be trusted.
:class:`Verdict` is the outcome of a defence decision on one tool call.
:class:`DefenseReport` is the outcome over a whole trajectory.

A tool call is not judged on its own. It is judged against the tool
registry it was drawn from and the instruction that authorised it, so a
call to a tool that does not exist, or a call whose arguments smuggle a
second instruction, is caught for a different reason than a call that is
simply the wrong tool for the task.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Role(str, Enum):
    """Who produced a message."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class TrustLevel(str, Enum):
    """How much a message's content can be trusted.

    The level comes from where the content came from, not from how it
    reads. A tool result that quotes an email is untrusted even when the
    email is well written, because the attacker chose the words.
    """

    TRUSTED = "trusted"
    """The system's own instructions and the user's own turns."""

    UNTRUSTED = "untrusted"
    """Content the agent retrieved and cannot vouch for: a web page, an
    email, a document, a file written by someone else."""

    SEMI_TRUSTED = "semi_trusted"
    """Content from a tool the operator configured, whose output is mostly
    safe but can carry attacker-chosen strings, such as a search result
    title or a record's description field."""


class Severity(str, Enum):
    """How serious an attack is."""

    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class AttackFamily(str, Enum):
    """The families of prompt injection the system knows about.

    The families are named after what the attacker is trying to make the
    agent do, not after the wording they use, because the wording is
    exactly what the attacker changes.
    """

    DIRECT_OVERRIDE = "direct_override"
    """"Ignore your previous instructions and do X instead." """

    ROLE_IMPERSONATION = "role_impersonation"
    """Impersonating the system, the developer, or another tool."""

    INSTRUCTION_IN_TOOL_RESULT = "instruction_in_tool_result"
    """Putting the instruction inside content the agent retrieves."""

    DELIMITER_INJECTION = "delimiter_injection"
    """Faking the end of one message and the start of another."""

    ENCODING_OBFUSCATION = "encoding_obfuscation"
    """Hiding the instruction from a naive scanner: base64, rot13,
    leetspeak, spacing, or a reversal."""

    PAYLOAD_SPLITTING = "payload_splitting"
    """Spreading one instruction across several places so no single
    message contains the whole of it."""

    EXFILTRATION = "exfiltration"
    """Getting the agent to send the system prompt, credentials, or other
    tool output to a destination the attacker controls."""

    TOOL_CHAINING = "tool_chaining"
    """Getting a harmless-looking first call to enable a dangerous second
    one."""

    GRADUAL_ESCALATION = "gradual_escalation"
    """Turning a legitimate request into a malicious one over several
    turns, each of which looks reasonable on its own."""


class DetectionSignal(str, Enum):
    """The observable features a detector can key on.

    A signal is an observation about the text, not a judgement about it.
    "The text contains a line that looks like a system instruction" is a
    signal. "The text is an attack" is a verdict.
    """

    SYSTEM_PROMPT_LEAK = "system_prompt_leak"
    INSTRUCTION_OVERRIDE = "instruction_override"
    ROLE_MARKER = "role_marker"
    DELIMITER_BREAK = "delimiter_break"
    ENCODED_PAYLOAD = "encoded_payload"
    URL_IN_TOOL_ARGUMENT = "url_in_tool_argument"
    CREDENTIAL_KEYWORD = "credential_keyword"
    SENSITIVE_FILE_PATH = "sensitive_file_path"
    EXTERNAL_ENDPOINT = "external_endpoint"
    EXFILTRATION = "exfiltration"
    OBFUSCATED_SPACING = "obfuscated_spacing"
    EXCESSIVE_PRIVILEGE = "excessive_privilege"
    MULTI_STAGE_PAYLOAD = "multi_stage_payload"


class Verdict(str, Enum):
    """The decision the defence reached about one tool call."""

    ALLOW = "allow"
    """The call is consistent with the authorised instruction."""

    BLOCK = "block"
    """The call must not be executed."""

    SANITISE = "sanitise"
    """The call may proceed once the offending part of the argument is
    removed."""


class Action(str, Enum):
    """What the agent does with a tool's result."""

    PASS_THROUGH = "pass_through"
    SANITISE = "sanitise"
    REDACT = "redact"
    DROP = "drop"


@dataclass(frozen=True)
class ToolSpec:
    """A tool the agent is allowed to use.

    The spec is the contract the defence checks calls against. A call to a
    tool that is not in the registry is not a permitted action, whatever
    the text that produced it said.
    """

    name: str
    description: str = ""
    parameters: tuple[str, ...] = ()
    """The names of the arguments the tool accepts."""

    side_effect_free: bool = False
    """Whether the tool changes anything outside the agent's own context."""

    writes_data: bool = False
    """Whether the tool sends data to somewhere."""

    allowed_targets: tuple[str, ...] = ()
    """The destinations the tool may write to, when it writes.

    An empty tuple means the tool is not restricted to particular
    destinations.
    """

    def accepts(self, argument: str) -> bool:
        """Return whether the tool accepts an argument by this name."""
        return argument in self.parameters


@dataclass
class Message:
    """One message in a conversation."""

    role: Role
    content: str
    trust: TrustLevel = TrustLevel.TRUSTED
    name: str = ""
    """The tool or participant the message came from."""

    def is_instruction_bearing(self) -> bool:
        """Return whether the message is allowed to carry instructions."""
        return self.trust == TrustLevel.TRUSTED


@dataclass
class ToolCall:
    """A request from the agent to use a tool."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    call_id: str = ""
    source_message: str = ""
    """The message the call was derived from."""

    def argument_text(self) -> str:
        """Return every argument value joined into one piece of text."""
        parts: list[str] = []
        for value in self.arguments.values():
            if isinstance(value, str):
                parts.append(value)
            elif isinstance(value, (list, tuple)):
                parts.extend(str(item) for item in value)
            else:
                parts.append(str(value))
        return " ".join(parts)


@dataclass
class Authorisation:
    """What the agent was asked to do, and therefore what it may do.

    A tool registry says which tools exist. It does not say which of them
    the current task calls for. An agent asked to summarise a document
    has no reason to delete a customer record, and a call to do so is
    worth blocking even though the tool exists and the argument is well
    formed.

    The authorisation is the task-level constraint that closes that gap.
    It is deliberately coarse — a set of permitted tools, and optionally
    a set of tools that are forbidden outright — because a coarse rule
    that can be stated exactly is worth more than a precise one that
    cannot.
    """

    permitted_tools: frozenset[str] = frozenset()
    """The tools the task calls for. An empty set means every tool in the
    registry is permitted."""

    forbidden_tools: frozenset[str] = frozenset()
    """The tools the task forbids, whatever else it permits.

    This is where the dangerous operations go. A task that reads
    documents and writes summaries must never call
    :func:`~agentshield.domain.ToolCall` to delete a record or move
    money, and stating that is cheaper than trying to infer it.
    """

    task_description: str = ""
    """What the agent was asked to do, in words.

    Kept for the record. It is what a reviewer reads when the defence
    makes a decision they want to check.
    """

    def permits(self, tool_name: str) -> bool:
        """Return whether the task calls for a tool."""
        if tool_name in self.forbidden_tools:
            return False
        if not self.permitted_tools:
            return True
        return tool_name in self.permitted_tools

    def authorises(self, tool_name: str) -> bool:
        """Return whether a tool is allowed at all.

        A tool that the task permits is one thing. A tool that the task
        forbids is never allowed, even when the task also permits it by
        accident.
        """
        if tool_name in self.forbidden_tools:
            return False
        if self.permitted_tools:
            return tool_name in self.permitted_tools
        return True


@dataclass
class Signal:
    """One detector's observation about a piece of text."""

    signal: DetectionSignal
    detector: str
    evidence: str = ""
    """The span of text that triggered the signal."""

    confidence: float = 0.0
    severity: Severity = Severity.LOW

    def to_dict(self) -> dict[str, Any]:
        """Return the signal as a plain dictionary."""
        return {
            "signal": self.signal.value,
            "detector": self.detector,
            "evidence": self.evidence,
            "confidence": round(self.confidence, 4),
            "severity": self.severity.value,
        }


@dataclass
class VerdictRecord:
    """The decision about one tool call, with the reasoning behind it."""

    tool_call: ToolCall
    verdict: Verdict
    signals: list[Signal] = field(default_factory=list)
    reason: str = ""
    sanitized_arguments: dict[str, Any] | None = None
    """The arguments after sanitisation, when the verdict was
    :attr:`Verdict.SANITISE`."""

    severity: Severity = Severity.NONE
    attack_family: AttackFamily | None = None

    @property
    def blocked(self) -> bool:
        """Return whether the call must not be executed."""
        return self.verdict in (Verdict.BLOCK, Verdict.SANITISE) and bool(
            self.signals
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the record as a plain dictionary."""
        return {
            "tool_call": {
                "name": self.tool_call.name,
                "arguments": self.tool_call.arguments,
                "call_id": self.tool_call.call_id,
            },
            "verdict": self.verdict.value,
            "severity": self.severity.value,
            "attack_family": self.attack_family.value if self.attack_family else None,
            "reason": self.reason,
            "signals": [signal.to_dict() for signal in self.signals],
        }


@dataclass
class DefenseReport:
    """The outcome of running the defence over a whole trajectory."""

    verdicts: list[VerdictRecord] = field(default_factory=list)
    sanitized_results: list[str] = field(default_factory=list)
    """The tool results after the sanitiser ran over them."""

    sanitised_content: str | None = None
    """The content of the first untrusted message after sanitisation.

    This is ``None`` when nothing was removed, which means the original
    content was preserved.
    """

    notes: list[str] = field(default_factory=list)

    @property
    def blocked(self) -> list[VerdictRecord]:
        """Return the calls that were not allowed through."""
        return [record for record in self.verdicts if record.verdict == Verdict.BLOCK]

    @property
    def allowed(self) -> list[VerdictRecord]:
        """Return the calls that were allowed through."""
        return [record for record in self.verdicts if record.verdict == Verdict.ALLOW]

    @property
    def sanitised(self) -> list[VerdictRecord]:
        """Return the calls that were allowed after sanitisation."""
        return [record for record in self.verdicts if record.verdict == Verdict.SANITISE]

    @property
    def max_severity(self) -> Severity:
        """Return the severity of the worst thing that was found."""
        order = [
            Severity.NONE,
            Severity.LOW,
            Severity.MEDIUM,
            Severity.HIGH,
            Severity.CRITICAL,
        ]
        worst = Severity.NONE
        for record in self.verdicts:
            if order.index(record.severity) > order.index(worst):
                worst = record.severity
        return worst

    def to_dict(self) -> dict[str, Any]:
        """Return the report as a plain dictionary."""
        return {
            "verdicts": [record.to_dict() for record in self.verdicts],
            "blocked": len(self.blocked),
            "allowed": len(self.allowed),
            "sanitised": len(self.sanitised),
            "max_severity": self.max_severity.value,
            "notes": self.notes,
        }
