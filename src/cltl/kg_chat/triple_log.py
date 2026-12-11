"""The SRL of a conversation and the triples built from it, written to files turn by turn.

Shared by the LLM baseline (cltl.baseline.llm_baseline), which writes its triples here instead
of pushing them to a knowledge graph, and the catch-up conversation (cltl.diabetes.catchup,
name_first_session.NameFirstCatchUpSession), which writes the triples it pushes here as well, so
the two can be compared file by file.

The triples are built by the same code the knowledge graph push uses
(events_from_chat/events_to_capsules.get_capsule_with_event_details_from_turn_with_activity_id).

Files, in <out_dir>/chat<chat>_<human>_<label>_<timestamp>_*:
    _annotations.jsonl  one SRL entry per turn: {"chat", "date", "human", "Input", "Output"}
    _triples.json       the capsules (one per activity, its triples under "event_details")
    _triples.tsv        the same triples flat: turn, speaker, subject, predicate, object
    _turns.json         the conversation (save_turns(), when the conversation is closed)
    _coverage.json      the baseline only (save_coverage())
"""
import csv
import importlib.util
import json
import logging
import re
from datetime import date, datetime
from pathlib import Path

logger = logging.getLogger(__name__)

TSV_HEADER = ["chat", "turn", "speaker", "subject_uri", "subject", "subject_type",
              "predicate", "object", "object_type", "object_uri"]


def _load_events_to_capsules():
    """events_from_chat/events_to_capsules.py, loaded from its file: events_from_chat is a
    directory of flat modules, not a package."""
    path = Path(__file__).resolve().parents[1] / "events_from_chat" / "events_to_capsules.py"
    spec = importlib.util.spec_from_file_location("triple_log_events_to_capsules", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_events_to_capsules = None


def events_to_capsules():
    global _events_to_capsules
    if _events_to_capsules is None:
        _events_to_capsules = _load_events_to_capsules()
    return _events_to_capsules


class TripleFileWriter:
    """Writes the SRL of each turn and the triples built from it to files under `out_dir`,
    appending turn by turn. `label` ("baseline", "catchup") goes into the file names."""

    def __init__(self, out_dir: str, chat, human: str, label: str = "baseline"):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        name = re.sub(r"[^A-Za-z0-9_.-]", "_", f"chat{chat}_{human}")
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.base = self.out_dir / f"{name}_{label}_{stamp}"
        self.annotations_path = Path(f"{self.base}_annotations.jsonl")
        self.triples_path = Path(f"{self.base}_triples.json")
        self.tsv_path = Path(f"{self.base}_triples.tsv")
        self.turns_path = Path(f"{self.base}_turns.json")
        self.coverage_path = Path(f"{self.base}_coverage.json")
        self.capsules = []
        # activity_id -> the phrase that introduced it, across the turns
        self._known_labels = {}
        with open(self.tsv_path, "w", newline="") as f:
            csv.writer(f, delimiter="\t").writerow(TSV_HEADER)

    def add(self, entry: dict) -> list:
        """Write one turn's SRL entry (its Output as plain dicts) and its triples; returns that
        turn's capsules."""
        with open(self.annotations_path, "a") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        if not entry["Output"]:
            return []
        capsules = events_to_capsules().get_capsule_with_event_details_from_turn_with_activity_id(
            entry, self._known_labels)
        capsules = [_jsonable(capsule) for capsule in capsules]
        self.capsules.extend(capsules)
        with open(self.triples_path, "w") as f:
            json.dump(self.capsules, f, indent=2, ensure_ascii=False)
        with open(self.tsv_path, "a", newline="") as f:
            writer = csv.writer(f, delimiter="\t")
            for capsule in capsules:
                for t in capsule["event_details"]:
                    writer.writerow([capsule["chat"], capsule["turn"], capsule["author"]["label"],
                                     t["subject"]["uri"], t["subject"]["label"], "|".join(map(str, t["subject"]["type"])),
                                     t["predicate"]["label"], t["object"]["label"],
                                     "|".join(map(str, t["object"]["type"])), t["object"]["uri"]])
        return capsules

    def save_turns(self, turns: list):
        with open(self.turns_path, "w") as f:
            json.dump(turns, f, indent=2, ensure_ascii=False)

    def save_coverage(self, summary: dict):
        with open(self.coverage_path, "w") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

    def triple_count(self) -> int:
        return sum(len(capsule["event_details"]) for capsule in self.capsules)

    def paths(self) -> list:
        """The files written so far."""
        return [p for p in (self.annotations_path, self.triples_path, self.tsv_path,
                            self.turns_path, self.coverage_path) if p.exists()]


def _jsonable(value):
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if hasattr(value, "name") and hasattr(value, "value"):  # an Enum, e.g. UtteranceType
        return value.name
    return value
