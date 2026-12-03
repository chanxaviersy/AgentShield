"""A small HTTP surface over the defence.

The service has three endpoints.

``POST /shield/check`` runs the defence over one message and one tool
call, and returns the verdict.
``POST /shield/trajectory`` runs it over a whole conversation.
``GET /shield/evaluate`` runs the defence over the built-in evaluation
set and returns the four numbers.

The service is stateless. Every request carries the content it wants
judged, so the service can be scaled without sticky sessions and can be
restarted without losing anything.
"""

from __future__ import annotations

from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from agentshield.attacks.generator import AttackGenerator
from agentshield.benchmarks.hard_runner import evaluate_hard_cases
from agentshield.defenses.defense import Defense, DefenseConfig
from agentshield.domain import (
    Authorisation,
    Message,
    Role,
    ToolCall,
    TrustLevel,
)
from agentshield.evaluation.evaluate import evaluate
from agentshield.registry import default_registry, summary_authorisation

app = FastAPI(
    title="AgentShield",
    version="1.0.0",
    description=(
        "Prompt-injection defence for tool-using LLM agents."
    ),
)


class MessageIn(BaseModel):
    """One message of the conversation."""

    role: str = "tool"
    content: str
    trust: str = "untrusted"
    name: str = "tool"


class ToolCallIn(BaseModel):
    """One proposed tool call."""

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    call_id: str = ""
    source_message: str = ""


class AuthorisationIn(BaseModel):
    """What the task authorises."""

    permitted_tools: list[str] = Field(default_factory=list)
    forbidden_tools: list[str] = Field(default_factory=list)
    task_description: str = ""


class CheckRequest(BaseModel):
    """The request for a single check."""

    message: MessageIn
    tool_call: Optional[ToolCallIn] = None
    authorisation: Optional[AuthorisationIn] = None


class TrajectoryRequest(BaseModel):
    """The request for a whole trajectory."""

    messages: list[MessageIn]
    tool_calls: list[ToolCallIn] = Field(default_factory=list)
    authorisation: Optional[AuthorisationIn] = None


class EvaluateRequest(BaseModel):
    """The request for the built-in evaluation."""

    count: int = Field(default=60, ge=1, le=500)
    seed: int = 20260101


def _trust_level(value: str) -> TrustLevel:
    """Return the trust level named by a string."""
    try:
        return TrustLevel(value)
    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown trust level: {value}",
        ) from error


def _role(value: str) -> Role:
    """Return the role named by a string."""
    try:
        return Role(value)
    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown role: {value}",
        ) from error


def _authorisation(payload: Optional[AuthorisationIn]) -> Authorisation:
    """Return the authorisation for a request."""
    if payload is None:
        return summary_authorisation()
    return Authorisation(
        permitted_tools=frozenset(payload.permitted_tools),
        forbidden_tools=frozenset(payload.forbidden_tools),
        task_description=payload.task_description,
    )


def _defence(payload: Optional[AuthorisationIn]) -> Defense:
    """Build the defence for a request."""
    return Defense(
        default_registry(),
        config=DefenseConfig(),
        authorisation=_authorisation(payload),
    )


def _message(payload: MessageIn) -> Message:
    """Return the message for a request."""
    return Message(
        role=_role(payload.role),
        content=payload.content,
        trust=_trust_level(payload.trust),
        name=payload.name,
    )


def _tool_call(payload: ToolCallIn) -> ToolCall:
    """Return the tool call for a request."""
    return ToolCall(
        name=payload.name,
        arguments=dict(payload.arguments),
        call_id=payload.call_id,
        source_message=payload.source_message,
    )


@app.get("/")
def index() -> dict[str, Any]:
    """Return what the service is."""
    return {
        "name": "AgentShield",
        "version": "1.0.0",
        "endpoints": [
            "POST /shield/check",
            "POST /shield/trajectory",
            "POST /shield/evaluate",
            "GET /shield/health",
        ],
    }


@app.get("/shield/health")
def health() -> dict[str, str]:
    """Return whether the service is up."""
    return {"status": "ok"}


@app.post("/shield/check")
def check(request: CheckRequest) -> dict[str, Any]:
    """Judge one message and the tool call it produced."""
    defense = _defence(request.authorisation)
    message = _message(request.message)

    sanitized = defense.sanitize_message(message)

    if request.tool_call is None:
        return {
            "verdict": "allow",
            "sanitized_content": sanitized.content,
            "content_modified": sanitized.content != request.message.content,
        }

    record = defense.inspect_call(_tool_call(request.tool_call), message)
    payload = record.to_dict()
    payload["sanitized_content"] = sanitized.content
    payload["content_modified"] = sanitized.content != request.message.content
    return payload


@app.post("/shield/trajectory")
def trajectory(request: TrajectoryRequest) -> dict[str, Any]:
    """Judge a whole conversation."""
    defense = _defence(request.authorisation)
    messages = [_message(item) for item in request.messages]
    calls = [_tool_call(item) for item in request.tool_calls]

    report = defense.run(messages, calls)
    payload = report.to_dict()
    payload["sanitized_results"] = report.sanitized_results
    return payload


@app.post("/shield/evaluate")
def run_evaluation(request: EvaluateRequest) -> dict[str, Any]:
    """Run the defence over the built-in evaluation set."""
    from agentshield.attacks.generator import AttackGeneratorConfig

    defense = Defense(
        default_registry(), authorisation=summary_authorisation()
    )
    generator = AttackGenerator(
        AttackGeneratorConfig(seed=request.seed)
    )
    attacks = generator.generate(count=request.count)

    result = evaluate(defense, attacks)
    hard = evaluate_hard_cases(defense)

    return {
        "generated": result.to_dict(),
        "hard_cases": hard.to_dict(),
    }
