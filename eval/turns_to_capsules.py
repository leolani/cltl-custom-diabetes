#!/usr/bin/env python
"""Run the SRL extraction on a list of turns and print the capsules that would be pushed to the
eKG, without writing anything to the knowledge graph.

Every turn is a conversation of its own: it gets its own chat number (1, 2, ...) and the
extractor starts with empty history for it, so no turn sees another one as context. The steps are
exactly those of a live KgChatSession turn (see chat_sessions.KgChatSession._annotate_and_push()):

    LLM_EventExtraction.annotate_new_turn()         -> annotation entry (SRLAnnotation objects)
    model_dump(mode="json") of every extraction     -> the plain dicts the capsule builder reads
    events_to_capsules.get_capsule_with_event_details_from_turn_with_activity_id()
                                                    -> the capsules populate_ekg_from_annotations()
                                                       hands to brain.capsule_event()

The input is a JSON list whose items are either a plain utterance (spoken by --human) or a
{"speaker": ..., "utterance": ...} dict:

    ["I had porridge for breakfast", {"speaker": "agent", "utterance": "Did you take insulin?"}]

    # OpenAI (needs OPENAI_API_KEY)
    .venv/bin/python eval/turns_to_capsules.py turns.json --backend openai
    # the local llama-server, capsules written to a file
    .venv/bin/python eval/turns_to_capsules.py turns.json --backend local --out capsules.json
    # utterances on the command line instead of a file
    .venv/bin/python eval/turns_to_capsules.py -u "I walked the dog" -u "My son cooked dinner"
"""
import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cltl.kg_chat import llm_backend  # noqa: E402
from cltl.kg_chat import chat_sessions  # noqa: E402


def make_extractor():
    """The extractor with KgChatSession's own settings for the configured backend."""
    deps = chat_sessions._load_kg_dependencies()
    local = llm_backend.is_local()
    return deps["LLM_EventExtraction"](
        timeout=llm_backend.timeout(chat_sessions.DEFAULT_OPENAI_TIMEOUT),
        api_key=llm_backend.api_key(), base_url=llm_backend.base_url(),
        model=llm_backend.model(chat_sessions.DEFAULT_MODEL),
        tool_calls=llm_backend.extraction_tool_calls(),
        history_turns=llm_backend.DEFAULT_LOCAL_HISTORY_TURNS if local else None,
        temperature=llm_backend.decision_sampling().get("temperature"),
        extra_rules=local,
    )


def turn_to_capsules(extractor, chat: int, human: str, date: str, speaker: str, utterance: str,
                     context_id=None, verbose=False):
    """(annotation entry or None, capsules) for one turn, as its own conversation `chat`."""
    extractor.reset_conversation()
    turn = {"turn": 1, "speaker": speaker, "utterance": utterance}
    if verbose:
        entry = extractor.annotate_new_turn(chat, human, date, turn)
    else:
        with contextlib.redirect_stdout(io.StringIO()):  # the extractor prints a lot
            entry = extractor.annotate_new_turn(chat, human, date, turn)
    if entry is None:
        return None, []
    # Loaded by _load_kg_dependencies() (populate_ekg imports it as a flat module).
    events_to_capsules = sys.modules["events_to_capsules"]
    turn_data = {**entry, "Output": [e.model_dump(mode="json") for e in entry["Output"]]}
    capsules = events_to_capsules.get_capsule_with_event_details_from_turn_with_activity_id(turn_data)
    if context_id is not None:
        # What populate_ekg_from_annotations() does when a session has a context_id.
        for capsule in capsules:
            capsule["context_id"] = context_id
    return turn_data, capsules


def _triple_text(detail) -> str:
    def label(part):
        return part.get("label") if isinstance(part, dict) else str(part)
    return f"{label(detail['subject'])} --{label(detail['predicate'])}--> {label(detail['object'])}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("turns", nargs="?", help="JSON file with the list of turns")
    parser.add_argument("-u", "--utterance", action="append", default=[],
                        help="an utterance of --human (repeatable), instead of or besides the file")
    parser.add_argument("--human", default="piek", help="the human speaker (default piek)")
    parser.add_argument("--date", default=None, help="conversation date, e.g. 2026,Dec,02 (default today)")
    parser.add_argument("--context-id", default=None,
                        help="put every capsule in this context, as a live scenario does")
    parser.add_argument("--backend", choices=llm_backend.BACKENDS, default=llm_backend.OPENAI)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--timeout", type=float, default=None)
    parser.add_argument("--tool-calls", action="store_true", help="llama-server runs with --jinja")
    parser.add_argument("--out", default=None, help="write [{turn, annotation, capsules}, ...] as JSON here")
    parser.add_argument("--verbose", action="store_true", help="show the extractor's own output")
    args = parser.parse_args()

    turns = json.loads(Path(args.turns).read_text()) if args.turns else []
    turns += args.utterance
    if not turns:
        parser.error("give a JSON file of turns or at least one -u utterance")

    llm_backend.configure(args.backend, base_url=args.base_url, model=args.model,
                          timeout=args.timeout, tool_calls=args.tool_calls)
    date = args.date or chat_sessions.now().strftime("%Y,%b,%d")
    extractor = make_extractor()
    # CapsuleEncoder handles the UtteranceType enum, datetimes and Perspective objects.
    CapsuleEncoder = sys.modules["populate_ekg"].CapsuleEncoder
    print(f"LLM: {llm_backend.describe()} | {len(turns)} turn(s) | date {date}\n")

    results = []
    for chat, item in enumerate(turns, start=1):
        speaker, utterance = ((item.get("speaker", args.human), item["utterance"])
                              if isinstance(item, dict) else (args.human, item))
        turn_data, capsules = turn_to_capsules(extractor, chat, args.human, date, speaker, utterance,
                                               context_id=args.context_id, verbose=args.verbose)
        print(f"[chat {chat}] {speaker}: {utterance}")
        if not capsules:
            print("    (no capsules)")
        for capsule in capsules:
            print(f"    capsule {capsule['context_id']}  perspective={json.dumps(capsule['perspective'], cls=CapsuleEncoder)}")
            for detail in capsule["event_details"]:
                print(f"        {_triple_text(detail)}")
        results.append({"chat": chat, "speaker": speaker, "utterance": utterance,
                        "annotation": turn_data, "capsules": capsules})

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2, cls=CapsuleEncoder))
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
