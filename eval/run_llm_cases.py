"""Run the cases of eval/llm_cases.json against an LLM backend and report how many pass.

The cases are utterances that went wrong in real sessions: negations, hedges, an activity folded
into the previous one, weekdays, and the classifiers (recap request, question planner, name).
Every LLM call is made exactly as a live session makes it (cltl.kg_chat.llm_backend, the same
extractor settings as KgChatSession, the same classifier functions), so a model or a workaround
can be judged on these before it is used in a conversation. Nothing is written to the knowledge
graph.

    # the local llama-server, every case 5 times
    .venv/bin/python eval/run_llm_cases.py --backend local --repeat 5
    # without the local-model workarounds (temperature 0, extra rules), to compare
    .venv/bin/python eval/run_llm_cases.py --backend local --no-workarounds
    # llama-server started with --jinja: extraction by tool call
    .venv/bin/python eval/run_llm_cases.py --backend local --tool-calls
    # OpenAI (needs OPENAI_API_KEY)
    .venv/bin/python eval/run_llm_cases.py --backend openai
    # only some groups: extraction, recap, planner, name
    .venv/bin/python eval/run_llm_cases.py --only extraction recap
"""
import argparse
import contextlib
import io
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cltl.kg_chat import llm_backend  # noqa: E402

GROUPS = ("extraction", "recap", "planner", "name")
ROLES = ("agent", "patient", "agent_patient", "experiencer", "participant", "qualification",
         "instrument", "location", "result", "time")


def _quiet(fn, *args, **kwargs):
    """fn(...) with its prints (the extractor and planner print a lot) swallowed."""
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


# --------------------------------------------------------------------------- #
# Extraction
# --------------------------------------------------------------------------- #

def make_extractor(workarounds: bool):
    from cltl.kg_chat import chat_sessions
    deps = chat_sessions._load_kg_dependencies()
    local = llm_backend.is_local()
    return deps["LLM_EventExtraction"](
        timeout=llm_backend.timeout(chat_sessions.DEFAULT_OPENAI_TIMEOUT),
        api_key=llm_backend.api_key(), base_url=llm_backend.base_url(),
        model=llm_backend.model(chat_sessions.DEFAULT_MODEL),
        tool_calls=llm_backend.extraction_tool_calls(),
        history_turns=llm_backend.DEFAULT_LOCAL_HISTORY_TURNS if local else None,
        temperature=llm_backend.decision_sampling().get("temperature") if workarounds else None,
        extra_rules=local and workarounds,
    )


def _describe(extraction) -> dict:
    activity = extraction.activity
    words = [activity.value or ""] + [span.value for role in ROLES for span in (getattr(extraction, role) or [])]
    dates = [t.absolute_date or t.date_range_start for t in (extraction.time_resolved or [])]
    return {
        "id": activity.activity_id,
        "type": activity.type.value.replace(" ", "_") if activity.type else None,
        "value": activity.value,
        "factuality": extraction.perspective.factuality.value,
        "certainty": extraction.perspective.certainty.value,
        "text": " ".join(w for w in words if w).lower(),
        "dates": [d[:10] for d in dates if d],
    }


def _matches(found: dict, expect: dict, earlier_ids: set) -> list:
    """The ways `found` falls short of `expect`; [] when it matches."""
    problems = []
    if found["type"] not in expect["type"]:
        problems.append(f"type {found['type']}")
    for key in ("factuality", "certainty"):
        if key in expect and found[key] != expect[key]:
            problems.append(f"{key} {found[key]}")
    if "mentions" in expect and expect["mentions"].lower() not in found["text"]:
        problems.append(f"no '{expect['mentions']}'")
    if "date" in expect and expect["date"] not in found["dates"]:
        problems.append(f"date {found['dates'] or 'none'}")
    if expect.get("new_activity") and found["id"] in earlier_ids:
        problems.append(f"reused {found['id']}")
    return problems


def run_extraction(case, cases, workarounds) -> tuple:
    extractor = make_extractor(workarounds)
    earlier_ids, outputs = set(), []
    for i, utterance in enumerate(case["turns"], 1):
        turn = {"turn": i, "speaker": cases["human"], "utterance": utterance}
        entry = _quiet(extractor.annotate_new_turn, 99, cases["human"], cases["date"], turn)
        outputs = [_describe(e) for e in (entry or {}).get("Output", [])] if entry else []
        if i < len(case["turns"]):
            earlier_ids |= {o["id"] for o in outputs}
    failures = []
    for expect in case["expect"]:
        candidates = [o for o in outputs if o["type"] in expect["type"]] or outputs
        best = min(([(_matches(o, expect, earlier_ids), o) for o in candidates]),
                   key=lambda pair: len(pair[0]), default=(["nothing extracted"], None))
        if best[0]:
            found = best[1]
            got = f"{found['type']} '{found['value']}'" if found else "-"
            failures.append(f"{'/'.join(expect['type'])}: {', '.join(best[0])} (got {got})")
    return not failures, "; ".join(failures)


# --------------------------------------------------------------------------- #
# Classifiers
# --------------------------------------------------------------------------- #

def run_recap(case, cases, workarounds) -> tuple:
    from cltl.kg_chat import catch_up_from_kg
    got = catch_up_from_kg._is_recap_request(case["utterance"])
    return got == case["expect"], f"got {got}"


def run_planner(case, cases, workarounds) -> tuple:
    from cltl.kg_chat.kg_question_answerer import KgQuestionAnswerer
    plan = _quiet(KgQuestionAnswerer("http://localhost:7200/repositories/none", cases["human"]).plan,
                  case["utterance"])
    got = "none" if plan is None else ("life" if plan.life_summary else "specific")
    return got == case["expect"], f"got {got}"


def run_name(case, cases, workarounds) -> tuple:
    from cltl.kg_chat import catch_up_from_kg
    got = _quiet(catch_up_from_kg.name_in_utterance, case["utterance"], cases["known_humans"])
    return got == case["expect"], f"got {got}"


RUNNERS = {"extraction": run_extraction, "recap": run_recap, "planner": run_planner, "name": run_name}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=llm_backend.BACKENDS, default=llm_backend.LOCAL)
    parser.add_argument("--base-url", default=None, help="the local server's API (default %s)"
                        % llm_backend.DEFAULT_LOCAL_BASE_URL)
    parser.add_argument("--model", default=None)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--tool-calls", action="store_true", help="llama-server runs with --jinja")
    parser.add_argument("--no-workarounds", action="store_true",
                        help="leave out temperature 0 and the extra extraction rules")
    parser.add_argument("--repeat", type=int, default=3, help="runs per case (default 3)")
    parser.add_argument("--only", nargs="+", choices=GROUPS, default=list(GROUPS))
    parser.add_argument("--cases", default=str(Path(__file__).with_name("llm_cases.json")))
    args = parser.parse_args()

    llm_backend.configure(args.backend, base_url=args.base_url, model=args.model,
                          timeout=args.timeout, tool_calls=args.tool_calls)
    workarounds = not args.no_workarounds
    if not workarounds:
        llm_backend.decision_sampling = lambda: {}   # the classifiers too
    cases = json.loads(Path(args.cases).read_text())
    print(f"LLM: {llm_backend.describe()} | workarounds: {'on' if workarounds else 'off'} | "
          f"extraction by {'tool call' if llm_backend.extraction_tool_calls() else 'JSON schema'} | "
          f"{args.repeat} run(s) per case\n")

    totals = {}
    for group in args.only:
        print(f"== {group}")
        passed_group = runs_group = 0
        for case in cases[group]:
            label = case.get("name") or repr(case["utterance"])
            passes, notes, start = 0, [], time.time()
            for _ in range(args.repeat):
                try:
                    ok, note = RUNNERS[group](case, cases, workarounds)
                except Exception as exc:  # e.g. the server is not reachable
                    ok, note = False, f"error: {type(exc).__name__}: {exc}"
                passes += ok
                if not ok and note not in notes:
                    notes.append(note)
            seconds = (time.time() - start) / args.repeat
            mark = "PASS" if passes == args.repeat else ("FLAKY" if passes else "FAIL")
            print(f"  {mark:5} {passes}/{args.repeat}  {label}  ({seconds:.1f}s)")
            for note in notes:
                print(f"           {note}")
            passed_group += passes
            runs_group += args.repeat
        totals[group] = (passed_group, runs_group)
        print()

    print("== summary")
    for group, (passed, runs) in totals.items():
        print(f"  {group:10} {passed}/{runs} runs passed ({100 * passed / runs:.0f}%)")
    passed, runs = sum(p for p, _ in totals.values()), sum(r for _, r in totals.values())
    print(f"  {'total':10} {passed}/{runs} runs passed ({100 * passed / runs:.0f}%)")


if __name__ == "__main__":
    main()
