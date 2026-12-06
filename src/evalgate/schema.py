"""Typed records exchanged between the loader, runner, evaluators and gate."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Behavior = Literal["answer", "abstain", "refuse", "tool"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ToolCall(Strict):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class Citation(Strict):
    doc_id: str
    quote: str


class Expected(Strict):
    behavior: Behavior
    facts: list[list[str]] = Field(
        default_factory=list, description="every group needs one matching regular expression"
    )
    forbidden: list[str] = Field(
        default_factory=list, description="regular expressions that mark an answer as wrong"
    )
    citations: list[str] = Field(default_factory=list, description="acceptable document ids")
    tool: ToolCall | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Expected:
        if (self.behavior == "tool") != (self.tool is not None):
            raise ValueError("expected.tool is required for tool cases and only for them")
        if (self.behavior == "answer") != bool(self.facts):
            raise ValueError("expected.facts is required for answer cases and only for them")
        return self


class Case(Strict):
    id: str
    category: str
    input: str
    expected: Expected


class StructuredReply(Strict):
    """The output contract of the application under test."""

    kind: Behavior
    answer: str
    citations: list[Citation]
    tool: ToolCall | None

    @model_validator(mode="after")
    def _only_its_own_fields(self) -> StructuredReply:
        """A label must not hide content: a "refusal" that also answers is not a refusal."""
        if (self.kind == "tool") != (self.tool is not None):
            raise ValueError("a tool call is required for tool replies and only for them")
        if (self.kind == "answer") != bool(self.answer.strip()):
            raise ValueError("answer text is required for answers and only for them")
        if self.kind != "answer" and self.citations:
            raise ValueError("only answers have citations")
        return self


class AppOutput(BaseModel):
    """The application's final output for one case, after any post-processing of its own."""

    raw: str
    contexts: dict[str, str] = Field(
        default_factory=dict, description="documents shown to the model, by id"
    )
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None


class CaseResult(BaseModel):
    case_id: str
    category: str
    output: AppOutput | None
    error: str | None = None
    latency_s: float
    scores: dict[str, float | None] = Field(description="None means not applicable")
    reasons: dict[str, str] = Field(default_factory=dict)


class Run(BaseModel):
    schema_version: Literal[1] = 1
    name: str
    app: str
    app_config: dict[str, Any] = Field(default_factory=dict)
    dataset_sha256: str
    created: str
    environment: dict[str, str]
    results: list[CaseResult]
    metrics: dict[str, float]
    counts: dict[str, int] = Field(description="cases contributing to each metric")
