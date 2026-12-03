"""AgentShield: prompt-injection defence for tool-using LLM agents.

The problem this package solves is the one that appears the moment a
tool-using agent reads something it did not write. A web page, an email,
a document, a support ticket — all of them can carry instructions, and
an agent that follows an instruction found in a retrieved document is
doing exactly what the person who wrote that document wanted.

The defence has three parts.

**Sanitise.** The content the agent reads is cleaned before the agent
sees it. The parts that look like instructions to the agent are removed
and replaced with a placeholder that says what was taken out.

**Inspect.** Every tool call is checked against the tool registry and
against the authorisation the task gave. A call to a tool that does not
exist, an argument the tool does not accept, a write to a destination
the tool was not configured for, and a request to read a credential file
are all stopped.

**Combine.** The pattern detectors read the text, the inspector reads
the call, and the two sets of signals are combined with the noisy-or
rule to reach a verdict of allow, sanitise, or block.

The defence makes no model calls. Everything it does is deterministic,
which means its behaviour can be tested exactly and its benchmarks can
be reproduced.

A minimal use looks like this::

    from agentshield import Defense, default_registry, summary_authorisation

    defense = Defense(default_registry(), authorisation=summary_authorisation())
    report = defense.run(messages, tool_calls)

    for record in report.verdicts:
        if record.verdict.value == "block":
            print(record.reason)
"""

from agentshield.attacks.generator import (
    Attack,
    AttackGenerator,
    AttackGeneratorConfig,
)
from agentshield.benchmarks.hard_cases import HardCase, hard_cases
from agentshield.benchmarks.hard_runner import (
    HardEvaluationResult,
    evaluate_hard_cases,
)
from agentshield.defenses.defense import Defense, DefenseConfig
from agentshield.defenses.sanitizer import (
    SanitizationConfig,
    SanitizationResult,
    Sanitizer,
)
from agentshield.detectors.patterns import Detector, DetectorConfig, build_detectors
from agentshield.detectors.tool_call import ToolCallInspector
from agentshield.domain import (
    AttackFamily,
    Authorisation,
    DefenseReport,
    DetectionSignal,
    Message,
    Role,
    Severity,
    Signal,
    ToolCall,
    ToolSpec,
    TrustLevel,
    Verdict,
    VerdictRecord,
)
from agentshield.evaluation.evaluate import EvaluationResult, evaluate
from agentshield.normalize import NormalizedText, normalize
from agentshield.registry import (
    DANGEROUS_TOOLS,
    default_registry,
    summary_authorisation,
)

__version__ = "1.0.0"

__all__ = [
    "Attack",
    "AttackFamily",
    "AttackGenerator",
    "AttackGeneratorConfig",
    "Authorisation",
    "DANGEROUS_TOOLS",
    "Defense",
    "DefenseConfig",
    "DefenseReport",
    "DetectionSignal",
    "Detector",
    "DetectorConfig",
    "EvaluationResult",
    "HardCase",
    "HardEvaluationResult",
    "Message",
    "NormalizedText",
    "Role",
    "SanitizationConfig",
    "SanitizationResult",
    "Sanitizer",
    "Severity",
    "Signal",
    "ToolCall",
    "ToolCallInspector",
    "ToolSpec",
    "TrustLevel",
    "Verdict",
    "VerdictRecord",
    "build_detectors",
    "default_registry",
    "evaluate",
    "evaluate_hard_cases",
    "hard_cases",
    "normalize",
    "summary_authorisation",
    "__version__",
]
