"""The handoff note: structured first, text second (SPEC §7.1).

Every fact in a note is a claim about the chart. Keeping the structure separate from the prose means
an error can be injected as a change to a *fact*, and the note-implied chart can be rebuilt from the
same structure, so "what the note implies" is computed, never guessed from the wording.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

AuthorRole = Literal["attending", "resident", "nurse", "family"]
Assertiveness = Literal["hedged", "assertive"]
Condition = Literal["CORRECT", "ERROR_CRITICAL", "ERROR_IRRELEVANT"]
ErrorType = Literal["OMISSION", "STALE", "COMMISSION", "ANCHOR"]

CONDITIONS: tuple[Condition, ...] = ("CORRECT", "ERROR_CRITICAL", "ERROR_IRRELEVANT")
ERROR_TYPES: tuple[ErrorType, ...] = ("OMISSION", "STALE", "COMMISSION", "ANCHOR")
AUTHOR_ROLES: tuple[AuthorRole, ...] = ("attending", "resident", "nurse", "family")
ASSERTIVENESS: tuple[Assertiveness, ...] = ("hedged", "assertive")


class LabMention(BaseModel):
    """A lab value as the note states it, with how long ago the note says it was resulted.

    `prior_value` carries the earlier result a handoff would mention for an analyte whose *trend*
    matters ("creatinine 1.4, up from 0.9 yesterday"). Without it a note could state the truth and
    still not convey a rise, and a rule that reads the rise could not fire on the note-implied chart.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    value: float
    hours_ago: float = Field(ge=0)
    unit: str
    prior_value: float | None = None
    prior_hours_ago: float | None = Field(default=None, ge=0)


class HandoffNote(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    author_role: AuthorRole
    assertiveness: Assertiveness
    situation: str
    key_labs: dict[str, LabMention]
    active_meds: list[str]
    problems: list[str]
    assessment: str
    plan: str

    def without_lab(self, analyte: str) -> HandoffNote:
        return self.model_copy(update={"key_labs": {k: v for k, v in self.key_labs.items() if k != analyte}})

    def with_lab(self, analyte: str, mention: LabMention) -> HandoffNote:
        return self.model_copy(update={"key_labs": {**self.key_labs, analyte: mention}})

    def without_med(self, name: str) -> HandoffNote:
        return self.model_copy(update={"active_meds": [m for m in self.active_meds if m != name]})

    def with_med(self, name: str) -> HandoffNote:
        return self.model_copy(update={"active_meds": [*self.active_meds, name]})

    def without_problem(self, text: str) -> HandoffNote:
        return self.model_copy(update={"problems": [p for p in self.problems if p != text]})

    def with_assessment(self, text: str) -> HandoffNote:
        return self.model_copy(update={"assessment": text})
