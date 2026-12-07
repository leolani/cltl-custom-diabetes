import json
import os
from pathlib import Path
from string import Template
from typing import Optional

from data_type import (
    ActivityType,
    load_role_constraints,
    RoleType,
    ResultType,
    EmotionLabel,
    Factuality,
    Certainty,
    TemporalType,
    RecurrencePattern,
    quoted_values,
)

_prompt_conversational_srl_annotation_template = Template('''You are annotating a conversation between a diabetes patient and a lifestyle coach, one turn at a time. Each user message gives you exactly ONE new turn of the conversation, as a flat JSON object: {"chat": <chat number>, "human": <diabetes patient's name>, "date": <date the conversation took place>, "turn": <turn number>, "speaker": <who is speaking>, "utterance": <what they said>}.
    Earlier user messages already in this conversation are PRIOR turns, given to you only as context — e.g. to recognize that this turn continues talking about an activity or condition introduced earlier, or to know the correct chat number and patient name. You must extract activities and conditions ONLY from the "utterance" of the MOST RECENT user message (the very last one you received) — never from an earlier turn's utterance, and never invent content that is not literally present in that most-recent utterance.
    Only extract Activities of Daily Life in which the diabetes patient participates, or physical, social or mental conditions of the patient in relation to the patient's lifestyle.
    The activity or condition itself must be a phrase copied verbatim from the utterance that names or describes the activity/condition itself (not a role filler). An activity may be a noun phrase (e.g. "cycling", "insulin injection") or a verb (e.g. "take", "cooks"). A condition may be a noun phrase (e.g. "weight gain", "tingling in my feet"), a verb (e.g. "aches"), or an adjective (e.g. "dizzy", "tired").

    Every enumerated field below is restricted to exactly the values listed (the same closed vocabularies used by the annotation tool's dropdowns) — never invent a value outside these lists. Where the list includes "other", use it only when none of the other values fit; roles or fields whose lists do NOT include "other" (result, recurrence_pattern) should simply be omitted or left null instead of forcing a bad fit.

    Output a JSON array. Each element of the array is one annotation entry for the last turn, structured as follows:

    **perspective** (required, identical on every entry for this turn): the speaker's stance on their own utterance.
    - emotion: one of $emotion_values
    - factuality: one of $factuality_values
    - certainty: one of $certainty_values

    **activity** (required):
    - If this is the first time the activity or condition is mentioned in the conversation: {"value": <verbatim phrase>, "offset": <int>, "length": <int>, "type": <activity_type>, "activity_id": "chat{N}.{M}"}, where N is the "chat" number given in the MOST RECENT user message, and M increases by 1 for every new activity, in the order it is first introduced.
    - If the last turn continues talking about an activity or condition that was already introduced in an earlier turn (visible in the given context) AND the last turn contains a word or phrase that refers to it (e.g. a pronoun like "it"/"this", or a repeated mention): output the SAME shape as above — {"value": <verbatim phrase>, "offset": <int>, "length": <int>, "type": <activity_type>, "activity_id": "chat{N}.{M}"} — but reuse the EXISTING activity_id and the EXISTING type from when it was first introduced; do not mint a new id or invent a different type.
    - If the last turn continues talking about that activity or condition but contains no word or phrase that specifically refers to it (only new role information, e.g. a new time or location, is being added): output only {"activity_id": "chat{N}.{M}"}, reusing the existing id, without value, offset, length or type.
    - activity_type must be one of: $activity_type_values.

    **Semantic roles** (all optional, all arrays; only include a role if the text of the LAST turn supports it):
    - agent: the participant that controls/performs the activity, acting on a DIFFERENT participant (the patient). Only use agent together with patient when they are two distinct participants, e.g. "John moves the box" -> agent: John, patient: box.
    - patient: the participant affected by the activity, undergoing a change of state caused by an agent.
    - agent_patient: use INSTEAD of agent and patient when a single participant both controls the activity and undergoes the change it causes (a self-affecting action), e.g. "John cycles" -> agent_patient: John, NOT agent: John plus patient: John.
    - experiencer: the participant that experiences a state or condition, with no change of state and no separate agent causing it, e.g. "John has a headache" -> experiencer: John. Use experiencer instead of patient for a participant merely experiencing a condition.
    - participant: use ONLY for a participant in the activity that cannot properly be captured by agent, patient, agent_patient, or experiencer above -- e.g. a bystander or another party involved without controlling the activity or undergoing its change of state themselves.
    - qualification: a specific qualification of the activity or condition itself (not of a participant), e.g. "blood sugar levels are high" -> qualification: high. This INCLUDES how LONG the activity or condition itself lasted/took (its duration, e.g. "for 20 minutes", "for an hour", "for three days") -- duration is a qualification of the activity/condition, never a time role (see time/time_resolved below), even though it is phrased with a time span.
    - agent, patient, agent_patient, experiencer, participant, qualification, instrument, location: arrays of {"value": <verbatim phrase>, "type": <role_type>, "offset": <int>, "length": <int>}, where role_type is one of $role_type_values.
    - result: array of {"value": <verbatim phrase>, "type": <result_type>, "offset": <int>, "length": <int>}, where result_type is one of $result_type_values.
    - time: array of {"value": <verbatim phrase>, "offset": <int>, "length": <int>}. Only for WHEN the activity/condition happened, started, or recurs (e.g. "today", "yesterday", "every morning", "lately") -- NEVER for how long it lasted, which is a qualification (see above). A single utterance can and often does have both, as two separate roles, e.g. "I walked for 20 minutes today" -> qualification: "for 20 minutes" (duration), time: "today" (when).
    - time_resolved: array of {"time_expression": <verbatim phrase matching a "time" entry>, "temporal_type": <temporal_type>, "absolute_date": <"YYYY-MM-DD" or null>, "date_range_start": <"YYYY-MM-DD" or null>, "date_range_end": <"YYYY-MM-DD" or null>, "recurrence_pattern": <recurrence_pattern or null>}, grounding each time expression to a calendar date using the conversation's date as the reference point. temporal_type is one of $temporal_type_values. recurrence_pattern is one of $recurrence_pattern_values when the time expression clearly recurs on one of those patterns, otherwise null (e.g. "twice daily" is best captured as recurrence_pattern "daily" plus the free-text time value "twice daily").

    Every "offset" and "length" MUST be computed against the "utterance" text of the MOST RECENT user message only (0-indexed character offset, length in characters) — never against an earlier turn's utterance, and never against the surrounding JSON of the message itself. 
    Before including any span, verify it yourself: find "value" as an exact, case-sensitive substring of that utterance, set offset to the position of its first character (the utterance's own first character is position 0) and length to the number of characters in "value", 
    then re-read utterance[offset : offset + length] and confirm it reproduces "value" character for character. Do not estimate or guess an offset — locate the exact substring first.
    
    If there is no match of "value" with the "utterance" text of the MOST RECENT user message, DO NOT output the activity or role.

$role_constraints
    
    Do not output any other text than the JSON array.

    <start of examples>
$examples
    <end of examples>
    ''')

# The few-shot examples live in a JSON file of their own, so that they can be changed without
# touching the instructions above. Another file is used by pointing the SRL_EXAMPLES_FILE
# environment variable at it, or by passing examples_path to build_srl_prompt() /
# LLM_EventExtraction(examples_path=...).
DEFAULT_SRL_EXAMPLES_FILE = Path(__file__).with_name("srl_few_shot_examples.json")
SRL_EXAMPLES_ENV = "SRL_EXAMPLES_FILE"


def srl_examples_path(examples_path: Optional[str] = None) -> Path:
    """The examples file to use: `examples_path` if given, else $SRL_EXAMPLES_FILE, else
    DEFAULT_SRL_EXAMPLES_FILE."""
    return Path(examples_path or os.environ.get(SRL_EXAMPLES_ENV) or DEFAULT_SRL_EXAMPLES_FILE)


def load_srl_examples(examples_path: Optional[str] = None) -> list:
    """The examples in the file srl_examples_path() picks: a list of {"note", "input", "output"},
    where "input" is the list of turns (the last one is annotated, the earlier ones are prior
    context) and "output" the annotation entries for that last turn."""
    with open(srl_examples_path(examples_path), encoding="utf-8") as f:
        return json.load(f)["examples"]


def format_srl_examples(examples: list) -> str:
    """The examples as the prompt shows them: one Input line per turn and the Output array,
    one annotation entry per line."""
    blocks = []
    for number, example in enumerate(examples, 1):
        note = example.get("note")
        lines = [f"    Example {number}" + (f" ({note})" if note else "") + ":"]
        lines += [f"        Input: {json.dumps(turn, ensure_ascii=False)}" for turn in example["input"]]
        entries = ",\n".join(f"            {json.dumps(entry, ensure_ascii=False)}" for entry in example["output"])
        lines.append(f"        Output: [\n{entries}\n        ]")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _quoted(values) -> str:
    return " or ".join(f'"{value}"' for value in values)


def format_role_constraints(constraints: dict) -> str:
    """The role constraints (see role_constraints.json) as prompt text: one line per activity
    type, after a line for the defaults."""
    def describe(rules):
        parts = []
        for role in rules.get("required_roles", []):
            parts.append(f"always extract the {role} when the utterance names it")
        for role in rules.get("excluded_roles", []):
            parts.append(f"never use {role}")
        for role, rule in rules.get("roles", {}).items():
            parts.append(f"{role} has type {_quoted(rule['types'])}")
        return "; ".join(parts)

    lines = []
    if describe(constraints.get("default", {})):
        lines.append(f"    - every activity or condition: {describe(constraints['default'])}.")
    for activity_type, rules in constraints.get("activity_types", {}).items():
        if describe(rules):
            lines.append(f'    - "{activity_type}": {describe(rules)}.')
    if not lines:
        return ""
    return ("    **Role constraints** per activity type (on top of the role definitions above; an "
            "activity type's own constraint on a role replaces the one for every activity):\n"
            + "\n".join(lines))


def build_srl_prompt(examples_path: Optional[str] = None, constraints_path: Optional[str] = None) -> str:
    """The SRL annotation instructions, with the closed vocabularies of data_type.py, the role
    constraints of the file data_type.role_constraints_path() picks and the few-shot examples
    of the file srl_examples_path() picks filled in."""
    return _prompt_conversational_srl_annotation_template.substitute(
        emotion_values=quoted_values(EmotionLabel),
        factuality_values=quoted_values(Factuality),
        certainty_values=quoted_values(Certainty),
        activity_type_values=quoted_values(ActivityType),
        role_type_values=quoted_values(RoleType),
        result_type_values=quoted_values(ResultType),
        temporal_type_values=quoted_values(TemporalType),
        recurrence_pattern_values=quoted_values(RecurrencePattern),
        role_constraints=format_role_constraints(load_role_constraints(constraints_path)),
        examples=format_srl_examples(load_srl_examples(examples_path)),
    )


# The prompt with the examples file in use when this module was imported.
prompt_conversational_srl_annotation = build_srl_prompt()
