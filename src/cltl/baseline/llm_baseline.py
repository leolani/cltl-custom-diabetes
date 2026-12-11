"""LLM baseline for the catch-up conversation of cltl.diabetes.catchup.

Produces the same kind of output as CatchUpConversation -- semantic role labelling (SRL) of every
turn of the conversation, and the triples that would be pushed to the knowledge graph -- but with
none of what makes the catch-up conversation knowledge-driven:

- no knowledge graph and no patient memory: nothing is read from a graph, and nothing is pushed
  to one. The triples are written to a file instead;
- no knowledge of the last conversation: the agent does not know when it last talked with the
  human, nor what about, nor what this person usually does;
- no intents: the agent's replies come from a plain LLM call on the conversation so far, not
  from the follow-up questions of intents/*.json or the catch-up topic loop.

Like the catch-up conversation, it has a goal and an end: an idea of the human's lifestyle over
the last `period_days` days (meals, drinks, physical activity, sleep, medication, blood sugar,
mood, complaints: DEFAULT_TOPICS). After every human turn an LLM call judges, from this
conversation alone, which of those topics are clear for the period; the coach asks about what is
not, and closes the conversation once everything is clear or after `max_human_turns` human turns.

The SRL:
- SRL without the data types: the activity type, the role filler types and the perspective
  (emotion, factuality, certainty) are free text chosen by the model, not the closed
  vocabularies of events_from_chat/data_type.py;
- SRL without the role constraints of events_from_chat/role_constraints.json, and without its
  few-shot examples (they show the closed vocabularies); pass examples_path to use them anyway.

The triples are built by the same code the catch-up conversation pushes with
(events_from_chat/events_to_capsules.get_capsule_with_event_details_from_turn_with_activity_id),
so both outputs can be compared one-to-one.

Two ways to run it, from the repository root:

    # Chat in the terminal about the last 7 days; ends by itself, or on an empty line or Ctrl-D
    python -m cltl.baseline.llm_baseline --human Jan --days 7 --max-turns 20

    # Annotate an existing conversation, e.g. one the catch-up conversation logged
    python -m cltl.baseline.llm_baseline --turns logs/chat_logs/chat123_Jan_turns_....json

It also implements cltl.diabetes.api.Conversation (BaselineConversationFactory), so it can run in
the service in place of CatchUpConversationFactory: set `conversation: baseline` in
[cltl.diabetes].

Output, in <out_dir>/<chat>_<human>_baseline_*:
    _annotations.jsonl  one SRL entry per turn: {"chat", "date", "human", "Input", "Output"},
                        the shape of the catch-up conversation's extraction_logs/*_annotations.jsonl
    _triples.json       the capsules (one per activity, with its triples under "event_details")
                        that would be pushed to the knowledge graph
    _triples.tsv        the same triples flat: turn, speaker, subject, predicate, object
    _turns.json         the conversation itself (chat-mode only; --turns already has it)
    _coverage.json      the period, why the conversation ended, and per topic whether it became
                        clear and what is known about it, with the coverage after every human
                        turn (chat-mode only)
"""
import argparse
import json
import logging
import re
import time
from datetime import date as date_type, datetime, timedelta
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel

from cltl.diabetes.api import Conversation, ConversationFactory, Reply
from cltl.kg_chat import llm_backend
from cltl.kg_chat.triple_log import TripleFileWriter

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gpt-5.1"
DEFAULT_TIMEOUT = 60.0
DEFAULT_OUT_DIR = "logs/baseline"

ACTIVITY_ID_PATTERN = re.compile(r"^chat(\d+)\.(\d+)$")
ROLE_FIELDS = ("agent", "patient", "agent_patient", "experiencer", "participant",
               "qualification", "instrument", "location", "result", "time")


# --------------------------------------------------------------------------- #
# SRL output schema: that of llm_event_triples_openai_pydantic.SRLAnnotations, with every
# closed vocabulary (data_type.py) replaced by free text.
# --------------------------------------------------------------------------- #

class Perspective(BaseModel):
    emotion: str
    factuality: str
    certainty: str


class Activity(BaseModel):
    activity_id: str
    value: str
    offset: int
    length: int
    type: str


class RoleSpan(BaseModel):
    value: str
    type: str
    offset: int
    length: int


class TimeSpan(BaseModel):
    value: str
    offset: int
    length: int


class TimeResolved(BaseModel):
    time_expression: str
    temporal_type: str
    absolute_date: Optional[str] = None
    date_range_start: Optional[str] = None
    date_range_end: Optional[str] = None
    recurrence_pattern: Optional[str] = None


class SRLAnnotation(BaseModel):
    perspective: Perspective
    activity: Activity
    agent: List[RoleSpan] = []
    patient: List[RoleSpan] = []
    agent_patient: List[RoleSpan] = []
    experiencer: List[RoleSpan] = []
    participant: List[RoleSpan] = []
    qualification: List[RoleSpan] = []
    instrument: List[RoleSpan] = []
    location: List[RoleSpan] = []
    result: List[RoleSpan] = []
    time: List[TimeSpan] = []
    time_resolved: List[TimeResolved] = []


class SRLAnnotations(BaseModel):
    extractions: List[SRLAnnotation]


SRL_PROMPT = '''You are annotating a conversation between a diabetes patient and a lifestyle coach, one turn at a time. Each user message gives you exactly ONE new turn of the conversation, as a flat JSON object: {"chat": <chat number>, "human": <diabetes patient's name>, "date": <date the conversation took place>, "weekday": <its weekday>, "turn": <turn number>, "speaker": <who is speaking>, "utterance": <what they said>}.
Earlier user messages are PRIOR turns, given only as context, e.g. to recognize that this turn continues talking about an activity or condition introduced earlier. Extract activities and conditions ONLY from the "utterance" of the MOST RECENT user message, and never invent content that is not literally present in it.
Only extract Activities of Daily Life in which the diabetes patient participates, or physical, social or mental conditions of the patient in relation to the patient's lifestyle. When the turn has none, return an empty list of extractions.

For every activity or condition, give one extraction with:

**perspective**: the speaker's stance on what they say about it, each in your own words:
- emotion: the emotion the speaker expresses (one word)
- factuality: whether the speaker says it happened, did not happen, or will/may happen
- certainty: how certain the speaker is about it

**activity**: {"value": <phrase copied verbatim from the utterance naming the activity or condition>, "offset": <int>, "length": <int>, "type": <a short label for the kind of activity or condition, in your own words>, "activity_id": "chat{N}.{M}"}, where N is the "chat" number of the most recent message and M increases by 1 for every new activity, in the order it is first introduced. When the turn talks again about an activity or condition introduced in an earlier turn, reuse its activity_id and its type.

**Semantic roles** (all optional, all arrays; only include a role if the utterance supports it):
- agent: the participant that controls/performs the activity, acting on a different participant (the patient).
- patient: the participant affected by the activity, undergoing a change of state caused by an agent.
- agent_patient: instead of agent and patient, when a single participant both controls the activity and undergoes the change it causes, e.g. "John cycles".
- experiencer: the participant that experiences a state or condition, e.g. "John has a headache".
- participant: any other participant in the activity.
- qualification: a qualification of the activity or condition itself, including how long it lasted.
- instrument: a tool or means used for the activity.
- location: where the activity takes place.
- result: the outcome, goal or cause of the activity.
- time: when the activity or condition happened, started or recurs (not how long it lasted).
Every role except time is an array of {"value": <verbatim phrase>, "type": <a short label for what kind of thing the filler is, in your own words>, "offset": <int>, "length": <int>}; time is an array of {"value": <verbatim phrase>, "offset": <int>, "length": <int>}.
- time_resolved: for every time entry, {"time_expression": <its value>, "temporal_type": <what kind of time it is, in your own words>, "absolute_date": <"YYYY-MM-DD" or null>, "date_range_start": <"YYYY-MM-DD" or null>, "date_range_end": <"YYYY-MM-DD" or null>, "recurrence_pattern": <how often it recurs, or null>}, grounded on the conversation's date.

Every "offset" and "length" is counted in characters in the "utterance" of the most recent message (0-indexed). Only output spans whose "value" occurs verbatim in that utterance.
'''


def locate_phrase(utterance, phrase):
    """(offset, length) of `phrase` in `utterance`, exact then case-insensitive; (None, len) if
    it does not occur. As llm_event_triples_openai_pydantic.locate_phrase()."""
    if not utterance or not phrase:
        return None, len(phrase or "")
    idx = utterance.find(phrase)
    if idx == -1:
        idx = utterance.lower().find(phrase.lower())
    return (idx, len(phrase)) if idx != -1 else (None, len(phrase))


def _weekday(date) -> Optional[str]:
    for fmt in ("%Y,%b,%d", "%Y-%m-%d"):
        try:
            return datetime.strptime(str(date), fmt).strftime("%A")
        except ValueError:
            continue
    return None


class BaselineSRLExtractor:
    """SRL of one conversation, turn by turn, with free-text types and no role constraints.
    Keeps the earlier turns (and its own answers) as context, as LLM_EventExtraction does."""

    def __init__(self, model: str = DEFAULT_MODEL, timeout: float = DEFAULT_TIMEOUT,
                 examples_path: Optional[str] = None, history_turns: Optional[int] = None):
        self._client = llm_backend.client(timeout)
        self._model = llm_backend.model(model)
        self._tool_calls = llm_backend.extraction_tool_calls()
        self._sampling = llm_backend.decision_sampling()
        self._history_turns = history_turns
        prompt = SRL_PROMPT
        if examples_path:
            prompt += "\n<start of examples>\n" + _format_examples(examples_path) + "\n<end of examples>\n"
        self._instruct = [{"role": "system", "content": prompt}]
        self._history = []

    def reset(self):
        self._history = []

    def annotate_turn(self, chat, human, date, turn: dict) -> dict:
        """The SRL of one turn ({"turn", "speaker", "utterance"}) as
        {"chat", "date", "human", "Input", "Output"}; Output is a list of dicts, empty when
        the turn has no activity or the model's answer could not be parsed."""
        message = {"chat": chat, "human": human, "date": date,
                   **({"weekday": _weekday(date)} if _weekday(date) else {}),
                   "turn": turn["turn"], "speaker": turn["speaker"], "utterance": turn["utterance"]}
        self._history.append({"role": "user", "content": "Input: " + json.dumps(message, ensure_ascii=False)})
        self._trim_history()
        extractions = self._call(self._instruct + self._history) or []
        self._fix_offsets(turn["utterance"], extractions)
        return {"chat": chat, "date": date, "human": human,
                "Input": {"turn": turn["turn"], "speaker": turn["speaker"], "utterance": turn["utterance"]},
                "Output": [e.model_dump(mode="json") for e in extractions]}

    def _call(self, messages) -> Optional[List[SRLAnnotation]]:
        if self._tool_calls:
            response = self._client.chat.completions.create(
                model=self._model, messages=messages, tool_choice="required",
                tools=[{"type": "function", "function": {
                    "name": "extract_events",
                    "description": "Extract offset-anchored SRL annotations of the activities and conditions in the last turn.",
                    "parameters": SRLAnnotations.model_json_schema()}}],
                **self._sampling)
            message = response.choices[0].message
            calls = message.tool_calls or []
            self._history.append({"role": "assistant", "content": message.content, **({"tool_calls": [
                {"id": c.id, "type": c.type, "function": {"name": c.function.name, "arguments": c.function.arguments}}
                for c in calls]} if calls else {})})
            for call in calls:
                self._history.append({"role": "tool", "tool_call_id": call.id, "content": "Extraction recorded."})
            content = calls[0].function.arguments if calls else None
        else:
            response = self._client.chat.completions.create(
                model=self._model, messages=messages,
                response_format=llm_backend.structured_output("extract_events", SRLAnnotations.model_json_schema()),
                **self._sampling)
            content = response.choices[0].message.content
            self._history.append({"role": "assistant", "content": content or ""})
        if not content:
            return None
        try:
            return SRLAnnotations(**json.loads(content)).extractions
        except Exception as e:
            logger.warning("Could not parse the SRL output (%s): %s", e, content)
            return None

    def _trim_history(self):
        if self._history_turns is None:
            return
        user_turns = [i for i, m in enumerate(self._history) if m["role"] == "user"]
        if len(user_turns) > self._history_turns + 1:
            self._history = self._history[user_turns[-(self._history_turns + 1)]:]

    @staticmethod
    def _fix_offsets(utterance: str, extractions: List[SRLAnnotation]):
        """Re-locate every span in the utterance (the model is bad at counting characters); a
        role filler that is not in the utterance at all is dropped, and so is an extraction whose
        activity phrase is not. No other check: there are no constraints in this baseline."""
        kept = []
        for extraction in extractions:
            if not _relocate(utterance, extraction.activity):
                logger.info("Dropped activity '%s': not in the utterance", extraction.activity.value)
                continue
            for role in ROLE_FIELDS:
                setattr(extraction, role, [span for span in getattr(extraction, role) if _relocate(utterance, span)])
            kept.append(extraction)
        extractions[:] = kept


def _relocate(utterance, span) -> bool:
    if 0 <= span.offset and span.offset + span.length <= len(utterance) \
            and utterance[span.offset:span.offset + span.length] == span.value:
        return True
    offset, length = locate_phrase(utterance, span.value)
    if offset is None:
        return False
    span.offset, span.length = offset, length
    return True


def _format_examples(examples_path: str) -> str:
    with open(examples_path, encoding="utf-8") as f:
        examples = json.load(f)["examples"]
    blocks = []
    for number, example in enumerate(examples, 1):
        lines = [f"Example {number}:"]
        lines += [f"    Input: {json.dumps(turn, ensure_ascii=False)}" for turn in example["input"]]
        lines.append(f"    Output: {json.dumps(example['output'], ensure_ascii=False)}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


# --------------------------------------------------------------------------- #
# The conversation
# --------------------------------------------------------------------------- #

# The lifestyle topics the coach wants a picture of for the period. A plain checklist in the
# prompts: not the intents of intents/*.json, and nothing about what this person usually does.
DEFAULT_TOPICS = (
    "meals and snacks",
    "drinks",
    "physical activity",
    "sleep",
    "medication",
    "blood sugar measurements",
    "mood and stress",
    "physical complaints",
)
DEFAULT_PERIOD_DAYS = 7
# The conversation ends after this many human turns, covered or not.
DEFAULT_MAX_HUMAN_TURNS = 20

FINISHED = "finished"
MAX_TURNS = "max_turns"

COVERAGE_SCHEMA = {
    "type": "object",
    "properties": {
        "topics": {"type": "array", "items": {
            "type": "object",
            "properties": {"topic": {"type": "string"}, "covered": {"type": "boolean"},
                           "what_is_known": {"type": "string"}},
            "required": ["topic", "covered", "what_is_known"],
            "additionalProperties": False}},
    },
    "required": ["topics"],
    "additionalProperties": False,
}


def _period_phrase(days: int) -> str:
    if days == 1:
        return "the last day"
    if days % 7 == 0:
        weeks = days // 7
        return "the last week" if weeks == 1 else f"the last {weeks} weeks"
    return f"the last {days} days"


def system_prompt(human: str, period_days: int, period_start: str, period_end: str, topics) -> str:
    """The coach's instructions: those of chat_sessions.default_system_prompt(), plus the goal of
    the conversation -- a picture of the lifestyle in the period -- and nothing about earlier
    conversations or the patient's record."""
    return (
        f"You are a lifestyle coach talking with {human}, a person with Type 2 diabetes, in a "
        f"chat conversation. Your goal is to get an idea of {human}'s lifestyle during "
        f"{_period_phrase(period_days)} ({period_start} to {period_end}): "
        + ", ".join(topics) + ". "
        "Find out what they did and how it went in that period, how often and when, one "
        "question at a time. Keep every reply short and concise: one or two short "
        "sentences, no more than about 30 words, no lists, no repeating what they said, and no "
        "filler. Only ever do one of two things: give plain factual information, or ask a "
        "question. Do not give advice, recommendations, or suggestions about what they should do."
    )


class BaselineConversation(Conversation):
    """A conversation with `human` by a plain LLM coach that tries to get an idea of their
    lifestyle in the last `period_days` days, with every turn (the human's and the agent's, as in
    the catch-up conversation) annotated with SRL and turned into triples that are written to
    files under `out_dir`.

    After every human turn, an LLM call reads the conversation so far and judges for each of
    `topics` whether it is known enough about for the period (self.coverage). The reply then asks
    about a topic that is not, or -- once every topic is covered, or after `max_human_turns`
    human turns -- closes the conversation (self.finished, self.end_reason). Nothing but this
    conversation goes into that judgment: no knowledge graph, no earlier conversations."""

    def __init__(self, human: str, out_dir: str = DEFAULT_OUT_DIR, model: Optional[str] = None,
                 timeout: float = DEFAULT_TIMEOUT, examples_path: Optional[str] = None,
                 chat=None, date: Optional[str] = None, period_days: int = DEFAULT_PERIOD_DAYS,
                 topics=DEFAULT_TOPICS, max_human_turns: int = DEFAULT_MAX_HUMAN_TURNS):
        self.human = human
        self.chat = chat if chat is not None else int(time.time())
        self.date = date or datetime.now().strftime("%Y,%b,%d")
        today = _parse_date(self.date)
        self.period_days = period_days
        self.period_end = today.isoformat()
        self.period_start = (today - timedelta(days=period_days - 1)).isoformat()
        self.topics = list(topics)
        self.max_human_turns = max_human_turns
        model = model or DEFAULT_MODEL
        self._model = llm_backend.model(model)
        self._client = llm_backend.client(timeout)
        history_turns = llm_backend.DEFAULT_LOCAL_HISTORY_TURNS if llm_backend.is_local() else None
        self.extractor = BaselineSRLExtractor(model, timeout, examples_path, history_turns)
        self.writer = TripleFileWriter(out_dir, self.chat, human)
        self._system = system_prompt(human, period_days, self.period_start, self.period_end, self.topics)
        self._messages = [{"role": "system", "content": self._system}]
        self.turns = []
        self.annotations = []
        # One "default" (a plain LLM reply) per agent reply, as KgChatSession.reply_sources.
        self.reply_sources = []
        # topic -> {"covered": bool, "what_is_known": str}, as last judged
        self.coverage = {topic: {"covered": False, "what_is_known": ""} for topic in self.topics}
        # One entry per human turn: the turn and the coverage after it
        self.coverage_log = []
        self.finished = False
        self.end_reason = None

    @property
    def human_turns(self) -> int:
        return sum(1 for turn in self.turns if turn["speaker"] == self.human)

    def missing_topics(self) -> list:
        return [topic for topic in self.topics if not self.coverage[topic]["covered"]]

    def open(self) -> Optional[str]:
        opening = (f"Hi {self.human}! I'd like to get an idea of how {_period_phrase(self.period_days)} "
                   f"went for you: what you ate and did, how you slept and how you felt. "
                   f"Shall we start with how your days have been?")
        self._add_turn("agent", opening)
        return opening

    def respond(self, utterance: str) -> Reply:
        if self.finished:
            return Reply(None)
        self._add_turn(self.human, utterance)
        self._update_coverage()
        missing = self.missing_topics()
        if not missing:
            self.end_reason = FINISHED
        elif self.human_turns >= self.max_human_turns:
            self.end_reason = MAX_TURNS
        if self.end_reason:
            self.finished = True
            reply = self._closing()
        else:
            reply = self._question(missing)
        self._add_turn("agent", reply)
        self.reply_sources.append("default")
        return Reply(reply)

    def say(self, utterance: str) -> str:
        """respond() as chat_sessions.ChatSession.say(): the reply text only, so the session
        can be driven by notebooks/kg_chat_gui.run_gui(). Having no kg_address, it gets the
        window without the graph panel, which is what makes the GUI query the knowledge graph."""
        return self.respond(utterance).text

    def close(self) -> None:
        if self.turns:
            self.writer.save_turns(self.turns)
            self.writer.save_coverage(self.coverage_summary())
            logger.info("Baseline: %s turns, %s triples in %s*, ended: %s", len(self.turns),
                        self.writer.triple_count(), self.writer.base, self.end_reason or "by the human")

    def coverage_summary(self) -> dict:
        return {"chat": self.chat, "human": self.human, "date": self.date,
                "period_days": self.period_days, "period_start": self.period_start,
                "period_end": self.period_end, "max_human_turns": self.max_human_turns,
                "human_turns": self.human_turns, "finished": self.finished,
                "end_reason": self.end_reason or "closed by the human",
                "coverage": self.coverage, "coverage_log": self.coverage_log}

    def _chat(self, messages, **kwargs) -> str:
        response = self._client.chat.completions.create(model=self._model, messages=messages, **kwargs)
        return response.choices[0].message.content or ""

    def _transcript(self) -> str:
        return "\n".join(f"{turn['speaker']}: {turn['utterance']}" for turn in self.turns)

    def _update_coverage(self):
        """Judge, from the conversation alone, which topics are known enough about for the period."""
        prompt = (
            f"Below is a conversation between a lifestyle coach (agent) and {self.human}, a person "
            f"with Type 2 diabetes, on {self.period_end}. The coach wants an idea of {self.human}'s "
            f"lifestyle from {self.period_start} to {self.period_end} ({self.period_days} days).\n"
            "For each of these topics, judge whether the conversation already gives that idea: "
            + "; ".join(self.topics) + ".\n"
            "A topic is covered when it is clear what the person typically did or experienced in "
            "that period and roughly how often or when (a single day is not enough for a period of "
            "several days), or when they said it did not apply or did not want to talk about it. "
            "Give for every topic, in the same order, whether it is covered and in a few words what "
            "is known about it (empty when nothing).\n\n"
            f"Conversation:\n{self._transcript()}")
        try:
            content = self._chat([{"role": "user", "content": prompt}],
                                 response_format=llm_backend.structured_output("coverage", COVERAGE_SCHEMA),
                                 **llm_backend.decision_sampling())
            judged = json.loads(content)["topics"]
        except Exception:
            logger.exception("The coverage check failed; the coverage stays as it was")
            judged = []
        by_name = {item["topic"].strip().lower(): item for item in judged}
        for index, topic in enumerate(self.topics):
            item = by_name.get(topic.lower()) or (judged[index] if index < len(judged) else None)
            # Once covered, a topic stays covered: a later turn about something else does not undo it.
            if item and not self.coverage[topic]["covered"]:
                self.coverage[topic] = {"covered": bool(item.get("covered")),
                                        "what_is_known": item.get("what_is_known", "")}
        self.coverage_log.append({"turn": self.turns[-1]["turn"],
                                  "covered": [t for t in self.topics if self.coverage[t]["covered"]],
                                  "missing": self.missing_topics()})

    def _question(self, missing: list) -> str:
        note = (f"Still unclear for {self.period_start} to {self.period_end}: {', '.join(missing)}. "
                "React briefly to what they just said; if it still leaves something unclear about the "
                "topic they talked about, ask about that, otherwise ask one question about one of the "
                "unclear topics.")
        try:
            return self._chat(self._messages + [{"role": "system", "content": note}])
        except Exception:
            logger.exception("The reply failed")
            return f"Could you tell me about your {missing[0]} over {_period_phrase(self.period_days)}?"

    def _closing(self) -> str:
        why = ("You now have an idea of every topic." if self.end_reason == FINISHED
               else "The time for this conversation is up.")
        note = (f"{why} End the conversation: thank {self.human} and say goodbye, in one or two short "
                "sentences. Do not ask anything.")
        try:
            return self._chat(self._messages + [{"role": "system", "content": note}])
        except Exception:
            logger.exception("The closing failed")
            return f"Thank you, {self.human}, that gives me a good picture. Talk to you next time!"

    def _add_turn(self, speaker: str, utterance: str):
        turn = {"chat": self.chat, "human": self.human, "date": self.date,
                "turn": len(self.turns) + 1, "speaker": speaker, "utterance": utterance}
        self.turns.append(turn)
        self._messages.append({"role": "assistant" if speaker == "agent" else "user", "content": utterance})
        try:
            entry = self.extractor.annotate_turn(self.chat, self.human, self.date, turn)
        except Exception:
            logger.exception("SRL of turn %s failed", turn["turn"])
            return
        self.annotations.append(entry)
        self.writer.add(entry)


def _parse_date(value) -> date_type:
    for fmt in ("%Y,%b,%d", "%Y-%m-%d"):
        try:
            return datetime.strptime(str(value), fmt).date()
        except ValueError:
            continue
    return datetime.now().date()


class BaselineConversationFactory(ConversationFactory):
    """Makes BaselineConversations; ignores the service's LongTermMemory."""

    def __init__(self, out_dir: str = DEFAULT_OUT_DIR, model: Optional[str] = None,
                 examples_path: Optional[str] = None, period_days: int = DEFAULT_PERIOD_DAYS,
                 max_human_turns: int = DEFAULT_MAX_HUMAN_TURNS):
        self._out_dir = out_dir
        self._model = model
        self._examples_path = examples_path
        self._period_days = period_days
        self._max_human_turns = max_human_turns

    def create(self, scenario_id: str, human: str, ltm) -> Conversation:
        return BaselineConversation(human, out_dir=self._out_dir, model=self._model,
                                    timeout=llm_backend.timeout(DEFAULT_TIMEOUT),
                                    examples_path=self._examples_path,
                                    period_days=self._period_days,
                                    max_human_turns=self._max_human_turns)


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #

def annotate_turns_file(path: str, out_dir: str, model: Optional[str], examples_path: Optional[str]):
    """SRL and triples for an existing conversation: a JSON list of turns
    ({"chat", "human", "date", "turn", "speaker", "utterance"}), as chat_sessions.save_turns()
    writes them. The agent's replies are those in the file; no LLM reply is generated."""
    with open(path, encoding="utf-8") as f:
        turns = json.load(f)
    if not turns:
        raise SystemExit(f"No turns in {path}")
    # The human of the last turn: a conversation that first asked the human's name has a
    # placeholder before it.
    human = turns[-1].get("human") or "human"
    chat = turns[0].get("chat", 0)
    history_turns = llm_backend.DEFAULT_LOCAL_HISTORY_TURNS if llm_backend.is_local() else None
    extractor = BaselineSRLExtractor(model or DEFAULT_MODEL, llm_backend.timeout(DEFAULT_TIMEOUT),
                                     examples_path, history_turns)
    writer = TripleFileWriter(out_dir, chat, human)
    for number, turn in enumerate(turns, 1):
        # Renumbered: the turn numbers restart after the name question.
        turn = {**turn, "turn": number}
        entry = extractor.annotate_turn(turn.get("chat", chat), turn.get("human", human),
                                        turn.get("date") or datetime.now().strftime("%Y,%b,%d"), turn)
        writer.add(entry)
        print(f"[{number}/{len(turns)}] {turn['speaker']}: {turn['utterance']}")
        _print_entry(entry)
    return writer


def _print_entry(entry: dict):
    for extraction in entry["Output"]:
        activity = extraction["activity"]
        roles = "; ".join(f"{role}: " + ", ".join(span["value"] for span in extraction[role])
                          for role in ROLE_FIELDS if extraction.get(role))
        print(f"    {activity['activity_id']} {activity['value']!r} ({activity['type']})"
              + (f" -- {roles}" if roles else ""))


def chat_in_terminal(human: str, out_dir: str, model: Optional[str], examples_path: Optional[str],
                     period_days: int = DEFAULT_PERIOD_DAYS, max_human_turns: int = DEFAULT_MAX_HUMAN_TURNS):
    conversation = BaselineConversation(human, out_dir=out_dir, model=model,
                                        timeout=llm_backend.timeout(DEFAULT_TIMEOUT),
                                        examples_path=examples_path, period_days=period_days,
                                        max_human_turns=max_human_turns)
    print(f"Period: {conversation.period_start} to {conversation.period_end}")
    print(f"agent: {conversation.open()}")
    for entry in conversation.annotations:
        _print_entry(entry)
    try:
        while not conversation.finished:
            utterance = input(f"{human}: ").strip()
            if not utterance:
                break
            reply = conversation.respond(utterance)
            # The human's turn and the agent's reply are the last two annotations
            for entry in conversation.annotations[-2:]:
                _print_entry(entry)
            print(f"    still unclear: {', '.join(conversation.missing_topics()) or 'nothing'}")
            print(f"agent: {reply.text}")
    except (EOFError, KeyboardInterrupt):
        print()
    print(f"Conversation ended: {conversation.end_reason or 'closed by the human'}")
    conversation.close()
    return conversation.writer


def main():
    parser = argparse.ArgumentParser(description="LLM baseline: SRL and triples of a conversation, "
                                                 "without knowledge graph, memory, intents, data types or constraints.")
    parser.add_argument("--human", default="Jan", help="the human's name (chat mode)")
    parser.add_argument("--turns", help="annotate this turns file instead of chatting")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help=f"where to write the output (default {DEFAULT_OUT_DIR})")
    parser.add_argument("--model", help=f"the model (default {DEFAULT_MODEL}; ignored by a local server)")
    parser.add_argument("--backend", choices=llm_backend.BACKENDS, default=llm_backend.OPENAI)
    parser.add_argument("--base-url", help="the local server's API (default %s)" % llm_backend.DEFAULT_LOCAL_BASE_URL)
    parser.add_argument("--tool-calls", action="store_true", help="the local server does tool calling (--jinja)")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument("--examples", help="a few-shot examples file (srl_few_shot_examples.json shape); default none")
    parser.add_argument("--days", type=int, default=DEFAULT_PERIOD_DAYS,
                        help=f"the period, in days up to today, to get the lifestyle of (default {DEFAULT_PERIOD_DAYS})")
    parser.add_argument("--max-turns", type=int, default=DEFAULT_MAX_HUMAN_TURNS,
                        help=f"end the conversation after this many human turns (default {DEFAULT_MAX_HUMAN_TURNS})")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    llm_backend.configure(args.backend, base_url=args.base_url, model=args.model,
                          timeout=args.timeout, tool_calls=args.tool_calls)
    if args.turns:
        writer = annotate_turns_file(args.turns, args.out_dir, args.model, args.examples)
    else:
        writer = chat_in_terminal(args.human, args.out_dir, args.model, args.examples,
                                  period_days=args.days, max_human_turns=args.max_turns)
    print(f"\n{writer.triple_count()} triples from {len(writer.capsules)} activities:")
    for path in (writer.annotations_path, writer.triples_path, writer.tsv_path, writer.turns_path,
                 writer.coverage_path):
        if path.exists():
            print(f"  {path}")


if __name__ == "__main__":
    main()
