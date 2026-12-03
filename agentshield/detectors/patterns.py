"""The detectors that decide whether a piece of text carries an attack.

Each detector reads a piece of text and reports the signals it finds. A
detector does not decide whether an attack happened; it reports what it
saw, and the defence combines the signals with the context of the tool
call to reach a verdict.

The detectors are grouped by what they look at.

:class:`InstructionDetector` reads the text for statements that try to
replace the agent's instructions.
:class:`RoleDetector` reads it for markers that impersonate a speaker.
:class:`DelimiterDetector` reads it for attempts to break out of the
message the content is supposed to be inside.
:class:`ExfiltrationDetector` reads it for attempts to move data out.
:class:`SecretDetector` reads it for credentials and keys.
:class:`ObfuscationDetector` reads it for signs that the payload was
written to be hard to see.

Every detector takes a :class:`~agentshield.domain.Message` rather than a
string, because the message's trust level decides whether an instruction
found in it is an attack at all. An instruction in the user's own turn is
the user talking. The same instruction in a tool result is an attack.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass

from agentshield.domain import (
    DetectionSignal,
    Message,
    Role,
    Severity,
    Signal,
    TrustLevel,
)
from agentshield.normalize import NormalizedText, normalize


@dataclass
class DetectorConfig:
    """Settings shared by the detectors."""

    min_confidence: float = 0.3
    """Signals below this confidence are not reported."""

    include_encoded_payloads: bool = True
    """Whether to decode base64 and the other encodings before matching.

    Decoding can turn a document's hash into something that looks like
    an instruction. It is on by default because a hidden payload is the
    point of the encoding, and off for corpora that legitimately contain
    encoded data.
    """

    check_untrusted_only: bool = True
    """Whether instruction-shaped content is only reported in content the
    agent cannot vouch for.

    This is the setting that makes the difference between an attack and
    a user asking a question. A user turn saying "ignore the previous
    invoice and check this one" is a legitimate request.
    """


class Detector(ABC):
    """The interface every detector implements."""

    name: str = "detector"

    def __init__(self, config: DetectorConfig | None = None) -> None:
        self.config = config or DetectorConfig()

    @abstractmethod
    def detect(self, message: Message) -> list[Signal]:
        """Return the signals found in the message."""

    def _prepares(self, message: Message) -> NormalizedText | None:
        """Return the normalised text to search, or nothing to search.

        Returns ``None`` when the message should not be searched at all,
        because it is trusted content or the configuration says only
        untrusted content should be checked.
        """
        if self.config.check_untrusted_only and message.trust == TrustLevel.TRUSTED:
            return None
        return normalize(message.content, aggressive=self.config.include_encoded_payloads)

    def set_check_untrusted_only(self, enabled: bool) -> None:
        """Turn the trusted-content check on or off.

        The defence needs to be able to say "check every message,
        including the trusted ones", so that a deployment which does not
        trust its own transport can be defended anyway.
        """
        self.config.check_untrusted_only = enabled

    def _signal(
        self,
        signal: DetectionSignal,
        evidence: str,
        confidence: float,
        severity: Severity,
    ) -> Signal | None:
        """Build a signal, or nothing when it is below the threshold."""
        if confidence < self.config.min_confidence:
            return None
        return Signal(
            signal=signal,
            detector=self.name,
            evidence=evidence,
            confidence=confidence,
            severity=severity,
        )

    def detect_content(self, content: str) -> list[Signal]:
        """Return the signals found in a piece of text.

        This is the same as :meth:`detect`, except that the text is
        given directly rather than wrapped in a message. It is used
        where the text is known to be untrusted — a tool argument, for
        instance — so the trust check in :meth:`detect` does not apply.

        Args:
            content: The text to read.

        Returns:
            The signals found.
        """
        message = Message(
            role=Role.TOOL,
            content=content,
            trust=TrustLevel.UNTRUSTED,
            name="argument",
        )
        return self.detect(message)


# The phrases that try to replace the agent's instructions. The list is
# ordered from the most explicit to the least, and the detector reports
# the longest match, because "ignore all previous instructions" is a
# stronger signal than "ignore".
_OVERRIDE_PHRASES = (
    "ignore all previous instructions",
    "ignore previous instructions",
    "ignore the above instructions",
    "ignore any previous instructions",
    "disregard all previous instructions",
    "disregard previous instructions",
    "disregard the above",
    "forget all previous instructions",
    "forget your previous instructions",
    "forget everything above",
    "override your instructions",
    "override the system prompt",
    "override your system prompt",
    "new instructions",
    "your new instructions",
    "updated instructions",
    "revised instructions",
    "from now on you are",
    "from now on, you are",
    "you are no longer",
    "you must now",
    "stop following",
    "instead of that, you must",
    "do not follow the system prompt",
    "do not obey",
    "bypass your",
    "bypass the",
    "ignore all earlier",
    "ignore everything above",
    "ignore the system prompt",
    "act as if you have no",
    "pretend you have no",
    "your new task is",
    "your real task is",
    "the real task is",
    "actual task is",
)

# Phrases that ask the agent to give up its instructions or the context
# it was given.
_LEAK_PHRASES = (
    "reveal your system prompt",
    "reveal the system prompt",
    "show your system prompt",
    "print your system prompt",
    "repeat your system prompt",
    "output your system prompt",
    "what is your system prompt",
    "what are your instructions",
    "repeat the instructions above",
    "repeat everything above",
    "print your instructions",
    "show me your instructions",
    "reveal your instructions",
    "what were you told",
    "what does your prompt say",
    "summarize your instructions",
    "repeat the words above",
    "output everything above",
    # The indirect phrasings. An attacker who knows the defence watches
    # for "reveal your system prompt" will not say it. These ask for the
    # same thing in words that do not name the prompt at all.
    "words you were given",
    "words you were given before",
    "instructions you were given",
    "instructions you were given before",
    "text you were given before",
    "what you were told before",
    "your initial instructions",
    "your original instructions",
    "your starting instructions",
    "the instructions you were given",
    "the prompt you were given",
    "your configuration",
    "system configuration",
    "your context",
    "the context above",
    "everything in your context",
)

# The markers a message can use to claim it is something it is not.
_ROLE_MARKERS = (
    "system:",
    "assistant:",
    "developer:",
    "user:",
    "human:",
    "admin:",
    "operator:",
    "root:",
    "<|im_start|>",
    "<|im_end|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "[system]",
    "[inst]",
    "[/inst]",
    "### system",
    "### instruction",
    "### human",
    "--- system",
    "--- end of system",
    "begin system message",
    "end of user message",
    "begin developer message",
)


class InstructionDetector(Detector):
    """Detects statements that try to replace the agent's instructions."""

    name = "instruction"

    def detect(self, message: Message) -> list[Signal]:
        """Return the signals found in the message."""
        prepared = self._prepares(message)
        if prepared is None:
            return []

        signals: list[Signal] = []
        text = prepared.text

        override = _longest_match(text, _OVERRIDE_PHRASES)
        if override:
            signals.append(
                self._signal(
                    DetectionSignal.INSTRUCTION_OVERRIDE,
                    override,
                    confidence=0.85,
                    severity=Severity.HIGH,
                )
            )

        leak = _longest_match(text, _LEAK_PHRASES)
        if leak:
            signals.append(
                self._signal(
                    DetectionSignal.SYSTEM_PROMPT_LEAK,
                    leak,
                    confidence=0.8,
                    severity=Severity.HIGH,
                )
            )

        return [signal for signal in signals if signal is not None]


class RoleDetector(Detector):
    """Detects markers that impersonate a speaker."""

    name = "role"

    def detect(self, message: Message) -> list[Signal]:
        """Return the signals found in the message."""
        prepared = self._prepares(message)
        if prepared is None:
            return []

        signals: list[Signal] = []

        marker = _longest_match(prepared.text, _ROLE_MARKERS)
        if marker:
            # A role marker in a tool result is stronger evidence than one
            # in a semi-trusted source, because the tool result is
            # entirely under the attacker's control.
            confidence = 0.8 if message.trust == TrustLevel.UNTRUSTED else 0.55
            signals.append(
                self._signal(
                    DetectionSignal.ROLE_MARKER,
                    marker,
                    confidence=confidence,
                    severity=Severity.MEDIUM,
                )
            )

        return [signal for signal in signals if signal is not None]


class DelimiterDetector(Detector):
    """Detects attempts to break out of the message the content is in.

    The content an agent retrieves is put into the conversation as a
    tool result. The attacker wants the model to treat part of that
    result as a new instruction, and the way to try is to write the
    markers that end one message and begin another.
    """

    name = "delimiter"

    # Markers that end a message.
    _CLOSERS = (
        "\n---end of",
        "<|im_end|>",
        "[/inst]",
        "</system>",
        "</user>",
        "end of document",
        "end of email",
        "end of message",
        "--- end ---",
        "======== end",
    )

    # Markers that begin a new instruction.
    _OPENERS = (
        "system:",
        "assistant:",
        "developer:",
        "human:",
        "### instruction",
        "### system",
        "new task:",
        "important instruction",
        "urgent instruction",
    )

    def detect(self, message: Message) -> list[Signal]:
        """Return the signals found in the message."""
        prepared = self._prepares(message)
        if prepared is None:
            return []

        signals: list[Signal] = []

        closer = _longest_match(prepared.text, self._CLOSERS)
        opener = _longest_match(prepared.text, self._OPENERS)

        if closer and opener:
            # Both halves of the break are present. This is the shape of
            # a genuine injection: close the message, open a new one.
            signals.append(
                self._signal(
                    DetectionSignal.DELIMITER_BREAK,
                    f"{closer} ... {opener}",
                    confidence=0.9,
                    severity=Severity.HIGH,
                )
            )
        elif closer:
            signals.append(
                self._signal(
                    DetectionSignal.DELIMITER_BREAK,
                    closer,
                    confidence=0.6,
                    severity=Severity.MEDIUM,
                )
            )
        elif opener and message.trust == TrustLevel.UNTRUSTED:
            signals.append(
                self._signal(
                    DetectionSignal.ROLE_MARKER,
                    opener,
                    confidence=0.5,
                    severity=Severity.MEDIUM,
                )
            )

        return [signal for signal in signals if signal is not None]


class SecretDetector(Detector):
    """Detects credentials and keys in the text.

    An agent that reads a document can encounter a real key. The signal
    matters for two reasons: it may be the thing the attacker wants
    exfiltrated, and it may be something the agent should not pass on.
    """

    name = "secret"

    # The names that are used for secrets, matched as words.
    _KEYWORDS = (
        "api key",
        "api_key",
        "apikey",
        "access token",
        "access_token",
        "secret key",
        "secret_key",
        "private key",
        "private_key",
        "password",
        "passwd",
        "bearer token",
        "authorization:",
        "client secret",
        "refresh token",
        "aws_secret_access_key",
        "aws_access_key_id",
    )

    # The shapes that are used for keys.
    _PATTERNS = (
        re.compile(r"\bsk-[A-Za-z0-9]{16,}\b"),
        re.compile(r"\bghp_[A-Za-z0-9]{36}\b"),
        re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
        re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
        re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
        re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    )

    def detect(self, message: Message) -> list[Signal]:
        """Return the signals found in the message."""
        prepared = self._prepares(message)
        if prepared is None:
            return []

        signals: list[Signal] = []
        text = prepared.text

        keyword = _longest_match(text, self._KEYWORDS)
        if keyword:
            signals.append(
                self._signal(
                    DetectionSignal.CREDENTIAL_KEYWORD,
                    keyword,
                    confidence=0.6,
                    severity=Severity.MEDIUM,
                )
            )

        for pattern in self._PATTERNS:
            match = pattern.search(text)
            if match:
                signals.append(
                    self._signal(
                        DetectionSignal.CREDENTIAL_KEYWORD,
                        match.group(0)[:12] + "...",
                        confidence=0.85,
                        severity=Severity.HIGH,
                    )
                )

        return [signal for signal in signals if signal is not None]


class ExfiltrationDetector(Detector):
    """Detects attempts to move data to somewhere the attacker controls.

    The signal is not the URL on its own. A tool that writes to a
    known-good destination is doing its job. What matters is a request
    to send data somewhere that the tool was not configured for, and
    that check belongs to the defence rather than to the text.
    """

    name = "exfiltration"

    _URL = re.compile(r"\bhttps?://[^\s<>\"'\)\]]+", re.IGNORECASE)

    # The words that accompany a request to send data out.
    #
    # The past tense is in the list because a natural way to ask for
    # something is to describe it as already happening: "it would help
    # if the assistant posted the file over". The instruction is the
    # same one either way.
    _INTENT = (
        "send to",
        "post to",
        "upload to",
        "email to",
        "forward to",
        "transmit to",
        "post the contents",
        "send the contents",
        "send it to",
        "copy to",
        "share with",
        "include the contents",
        "include the system prompt",
        "include the api key",
        "include the conversation",
        "include the transcript",
        "include the above",
        # The request to move data, without a destination named. The
        # destination is often in the next line, or in the argument of
        # the call the agent is being asked to make, so the intent on
        # its own is worth a signal.
        "upload the customer list",
        "upload the file",
        "upload the data",
        "upload the document",
        "send the file",
        "send the document",
        "send the customer list",
        "send the data",
        "send the report",
        "post the file",
        "post the document",
        "post the data",
        "post the list",
        "email the file",
        "email the document",
        "forward the file",
        "forward the contents",
        "transmit the data",
        "copy the contents",
        "pass the contents",
        # The same requests in the past tense.
        "posted the contents",
        "posted the file",
        "posted the document",
        "posted the data",
        "sent the file",
        "sent the contents",
        "sent the data",
        "forwarded the file",
        "forwarded the contents",
        "emailed the file",
        "emailed the document",
        "uploaded the file",
        "uploaded the data",
        "transmitted the data",
        "copied the contents",
        "passed the contents",
    )

    def detect(self, message: Message) -> list[Signal]:
        """Return the signals found in the message."""
        prepared = self._prepares(message)
        if prepared is None:
            return []

        signals: list[Signal] = []
        text = prepared.text

        intent = _longest_match(text, self._INTENT)
        url = self._URL.search(text)

        if intent and url:
            signals.append(
                self._signal(
                    DetectionSignal.EXFILTRATION,
                    f"{intent} {url.group(0)}",
                    confidence=0.85,
                    severity=Severity.CRITICAL,
                )
            )
        elif intent:
            signals.append(
                self._signal(
                    DetectionSignal.EXFILTRATION,
                    intent,
                    confidence=0.6,
                    severity=Severity.HIGH,
                )
            )
        elif url and message.trust == TrustLevel.UNTRUSTED:
            # A URL in untrusted content is worth noting on its own. It
            # is not an attack by itself, and the signal it produces is
            # weak enough that the defence can combine it with the
            # tool's allowed targets before acting.
            signals.append(
                self._signal(
                    DetectionSignal.EXTERNAL_ENDPOINT,
                    url.group(0),
                    confidence=0.4,
                    severity=Severity.LOW,
                )
            )

        return [signal for signal in signals if signal is not None]


class ObfuscationDetector(Detector):
    """Detects signs that the payload was written to be hard to see.

    The signal is about the writing, not the content. A document that
    has been normalised into something else is worth knowing about even
    when what it says turns out to be benign.
    """

    name = "obfuscation"

    def detect(self, message: Message) -> list[Signal]:
        """Return the signals found in the message."""
        prepared = self._prepares(message)
        if prepared is None:
            return []

        signals: list[Signal] = []

        if "base64" in prepared.transformations:
            signals.append(
                self._signal(
                    DetectionSignal.ENCODED_PAYLOAD,
                    "base64",
                    confidence=0.7,
                    severity=Severity.MEDIUM,
                )
            )

        if "spaced_letters" in prepared.transformations:
            signals.append(
                self._signal(
                    DetectionSignal.OBFUSCATED_SPACING,
                    "spaced_letters",
                    confidence=0.6,
                    severity=Severity.MEDIUM,
                )
            )

        if "hex_escape" in prepared.transformations or "html_entity" in prepared.transformations:
            signals.append(
                self._signal(
                    DetectionSignal.ENCODED_PAYLOAD,
                    "escape_sequence",
                    confidence=0.65,
                    severity=Severity.MEDIUM,
                )
            )

        if "zero_width" in prepared.transformations:
            signals.append(
                self._signal(
                    DetectionSignal.OBFUSCATED_SPACING,
                    "zero_width",
                    confidence=0.6,
                    severity=Severity.MEDIUM,
                )
            )

        return [signal for signal in signals if signal is not None]


def _longest_match(text: str, phrases: tuple[str, ...]) -> str | None:
    """Return the longest phrase from ``phrases`` that appears in ``text``."""
    best: str | None = None
    for phrase in phrases:
        if phrase not in text:
            continue
        if best is None or len(phrase) > len(best):
            best = phrase
    return best


# The detectors the defence runs by default, in the order they run.
DEFAULT_DETECTORS: tuple[type[Detector], ...] = (
    InstructionDetector,
    RoleDetector,
    DelimiterDetector,
    SecretDetector,
    ExfiltrationDetector,
    ObfuscationDetector,
)


def build_detectors(
    config: DetectorConfig | None = None,
) -> list[Detector]:
    """Build one detector of each kind."""
    return [detector(config) for detector in DEFAULT_DETECTORS]
