"""
Closed vocabularies shared by the LLM extraction prompt (prompts.py), the Pydantic
models (llm_event_triples_openai_pydantic.py) and the annotation tool's dropdowns
(src/cltl/annotation/annotation_tool.html, via generate_dropdown_values.py). Keeping
these enums in one place means the prompt, the code and the tool can never drift
out of sync — change a value here and regenerate dropdown_values.js.
"""

import json
import os
from enum import Enum
from pathlib import Path
from typing import Optional


class ActivityType(str, Enum):
        exercise = "exercise"
        measurement = "measurement"
        sleep = "sleep"
        take_food = "take_food"
        take_drink = "take_drink"
        take_medicine = "take_medicine"
        advise = "advise"
        social = "social"
        diet = "diet"
        treatment = "treatment"
        physical_condition = "physical condition"
        social_condition = "social condition"
        mental_condition = "mental condition"
        symptom = "symptom"
        disease = "disease"
        other = "other"


class SemanticRole(str, Enum):
        """The semantic roles an activity/condition annotation can carry (not to be confused
        with RoleType below, which is the closed vocabulary of *values* a role can take,
        e.g. person/object/tool).

        - agent: the participant that controls/performs the activity, acting on someone or
          something else (e.g. "John moves the box" -> agent: John).
        - patient: the participant affected by the activity, undergoing a change of state
          caused by an agent (e.g. "John moves the box" -> patient: box).
        - agent_patient: a single participant that both controls the activity and undergoes
          the change it causes (self-affecting action) — use instead of separate agent and
          patient roles when they are the same participant (e.g. "John cycles" -> agent_patient:
          John, not agent: John + patient: John).
        - experiencer: the participant that experiences a state or condition, with no change
          of state and no agent causing it (e.g. "John has a headache" -> experiencer: John).
        - participant is used for anything that cannot properly be captured by aget, patient, and experiencerI
        - specific qualification of an activity or event (e.g. "blood suger levels are high" -> qualification: high)
        - instrument: a tool or means used to perform the activity.
        - location: where the activity takes place.
        - result: the outcome or goal that is the effect of the activity.
        - time: when the activity occurs.
        """
        agent = "agent"
        patient = "patient"
        agent_patient = "agent_patient"
        experiencer = "experiencer"
        participant = "participant"
        qualification = "qualification"
        instrument = "instrument"
        location = "location"
        result = "result"
        time = "time"


# Roles that behave like agent/patient/instrument/location — i.e. everything except
# "result" (its own closed vocabulary, see ROLE_TYPES below) and "time" (free-text value with
# no type at all).
PARTICIPANT_ROLES = [
        SemanticRole.agent, SemanticRole.patient, SemanticRole.agent_patient, SemanticRole.experiencer,
        SemanticRole.instrument, SemanticRole.location,
]


class RoleType(str, Enum):
        person = "person"
        group = "group"
        organization = "organization"
        object = "object"
        substance = "substance"
        food = "food"
        drink = "drink"
        medication = "medication"
        vehicle = "vehicle"
        tool = "tool"
        place = "place"
        city = "city"
        country = "country"
        indoor = "indoor"
        outdoor = "outdoor"
        condition = "condition"
        activity = "activity"
        body_part = "body_part"
        body_function = "body_function"
        other = "other"


class ResultType(str, Enum):
        goal = "goal"
        impact = "impact"
        cause = "cause"


class EmotionLabel(str, Enum):
        admiration = "admiration"
        amusement = "amusement"
        anger = "anger"
        annoyance = "annoyance"
        approval = "approval"
        caring = "caring"
        confusion = "confusion"
        curiosity = "curiosity"
        desire = "desire"
        disappointment = "disappointment"
        disapproval = "disapproval"
        disgust = "disgust"
        embarrassment = "embarrassment"
        excitement = "excitement"
        fear = "fear"
        gratitude = "gratitude"
        grief = "grief"
        joy = "joy"
        love = "love"
        nervousness = "nervousness"
        optimism = "optimism"
        pride = "pride"
        realization = "realization"
        relief = "relief"
        remorse = "remorse"
        sadness = "sadness"
        surprise = "surprise"
        neutral = "neutral"


class Factuality(str, Enum):
        confirm = "confirm"
        deny = "deny"
        expect = "expect"


class Certainty(str, Enum):
        certain = "certain"
        uncertain = "uncertain"
        neutral = "neutral"


class TemporalType(str, Enum):
        point = "point"
        range = "range"
        duration = "duration"
        recurring = "recurring"
        vague = "vague"


class RecurrencePattern(str, Enum):
        daily = "daily"
        regularly = "regularly"
        often = "often"
        now_and_then = "now-and-then"
        sometimes = "sometimes"
        rarely = "rarely"


# The annotation tool's dropdowns (src/cltl/annotation/annotation_tool.html) group the 28
# EmotionLabel values by sentiment for display; this is the single source of truth for that
# grouping, shared by the annotation tool's generated dropdown_values.js (see
# src/cltl/annotation/generate_dropdown_values.py) and kept separate from "neutral", which is
# pinned as the default rather than shown in any group.
EMOTION_GROUPS = {
        "positive": [EmotionLabel.admiration, EmotionLabel.amusement, EmotionLabel.approval, EmotionLabel.caring,
                     EmotionLabel.curiosity, EmotionLabel.desire, EmotionLabel.excitement, EmotionLabel.gratitude,
                     EmotionLabel.joy, EmotionLabel.love, EmotionLabel.optimism, EmotionLabel.pride, EmotionLabel.relief],
        "negative": [EmotionLabel.anger, EmotionLabel.annoyance, EmotionLabel.confusion, EmotionLabel.disappointment,
                     EmotionLabel.disapproval, EmotionLabel.disgust, EmotionLabel.embarrassment, EmotionLabel.fear,
                     EmotionLabel.grief, EmotionLabel.nervousness, EmotionLabel.remorse, EmotionLabel.sadness],
        "ambiguous": [EmotionLabel.realization, EmotionLabel.surprise],
}

DEFAULT_EMOTION = EmotionLabel.neutral
DEFAULT_CERTAINTY = Certainty.neutral
DEFAULT_FACTUALITY = Factuality.confirm

# Role-type dropdown per role, matching the annotation tool's ROLE_TYPES map: "result" has its
# own closed vocabulary (no "other"), every other role uses the shared RoleType list.
ROLE_TYPES = {
        "default": list(RoleType),
        "result": list(ResultType),
}


def quoted_values(enum_cls) -> str:
        """Render an enum's values as a quoted, comma-separated list for embedding in prompt text."""
        return ", ".join(f'"{member.value}"' for member in enum_cls)

# Constraints on the roles per activity type, in an editable JSON file (role_constraints.json;
# its _comment explains the format). Another file is used by pointing the ROLE_CONSTRAINTS_FILE
# environment variable at it, or by passing a path to load_role_constraints().
DEFAULT_ROLE_CONSTRAINTS_FILE = Path(__file__).with_name("role_constraints.json")
ROLE_CONSTRAINTS_ENV = "ROLE_CONSTRAINTS_FILE"
DROP = "drop"


def role_constraints_path(path: Optional[str] = None) -> Path:
        """The constraints file to use: `path` if given, else $ROLE_CONSTRAINTS_FILE, else
        DEFAULT_ROLE_CONSTRAINTS_FILE."""
        return Path(path or os.environ.get(ROLE_CONSTRAINTS_ENV) or DEFAULT_ROLE_CONSTRAINTS_FILE)


def _role_type_values(role: str) -> set:
        return {member.value for member in ROLE_TYPES.get(role, ROLE_TYPES["default"])}


def _check_role_rules(where: str, rules: dict):
        """Raise ValueError when a block of the constraints file names a role, type or activity
        type outside the closed vocabularies above -- a typo would otherwise silently do nothing."""
        roles = {member.value for member in SemanticRole}
        for key in ("required_roles", "excluded_roles"):
                for role in rules.get(key, []):
                        if role not in roles:
                                raise ValueError(f"{where}: {key} names unknown role '{role}'")
        for role, rule in rules.get("roles", {}).items():
                if role not in roles or role == SemanticRole.time.value:
                        raise ValueError(f"{where}: no typed role '{role}'")
                allowed = _role_type_values(role)
                types = rule.get("types", [])
                unknown = [t for t in types if t not in allowed]
                if not types or unknown:
                        raise ValueError(f"{where}: role '{role}' needs types from {sorted(allowed)}, got {types}")
                otherwise = rule.get("otherwise")
                if otherwise is not None and otherwise != DROP and otherwise not in types:
                        raise ValueError(f"{where}: role '{role}' otherwise must be \"{DROP}\" or one of {types}, got '{otherwise}'")


def load_role_constraints(path: Optional[str] = None) -> dict:
        """The constraints file role_constraints_path() picks, checked against the vocabularies:
        {"default": {...}, "activity_types": {<activity type value>: {...}}}."""
        with open(role_constraints_path(path), encoding="utf-8") as f:
                constraints = json.load(f)
        constraints.setdefault("default", {})
        constraints.setdefault("activity_types", {})
        _check_role_rules("default", constraints["default"])
        activity_types = {member.value for member in ActivityType}
        for activity_type, rules in constraints["activity_types"].items():
                if activity_type not in activity_types:
                        raise ValueError(f"unknown activity type '{activity_type}' (one of {sorted(activity_types)})")
                _check_role_rules(activity_type, rules)
        return constraints


def role_constraints_for(constraints: dict, activity_type) -> dict:
        """The rules for one activity type (an ActivityType or its value, or None): the default
        rules plus the activity type's own; the required and excluded roles of both count, and
        the activity type's rule for a role replaces the default rule for that role."""
        value = getattr(activity_type, "value", activity_type)
        default = constraints.get("default", {})
        own = constraints.get("activity_types", {}).get(value, {}) if value else {}
        def both(key):
                return list(dict.fromkeys(default.get(key, []) + own.get(key, [])))
        return {
                "required_roles": both("required_roles"),
                "excluded_roles": both("excluded_roles"),
                "roles": {**default.get("roles", {}), **own.get("roles", {})},
        }
