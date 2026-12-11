"""
kg_chat_gui.py
===============
A single-window Tkinter chat UI for driving a `ChatSession` / `KgChatSession`
(chat_sessions.py), as an alternative to `ChatSession.run_interactive()`'s
terminal `input()` loop.

- The whole conversation (both the human's and the agent's turns) is shown scrolling in one
  window, instead of being interleaved into the notebook's cell output.
- The human types their line into an entry box built into the bottom of that *same* window --
  there's no separate popup/dialog for input, and no terminal `input()` prompt.
- Every agent turn is tagged **[KG]** or **[LLM]** so it's visible at a glance whether that
  reply came from a knowledge-graph gap question or the default LLM reply -- read from
  `session.reply_sources` (one "gap"/"default"/"timeout" entry per agent turn, appended by
  `KgChatSession.say()`; see chat_sessions.py). A plain `ChatSession` has no `reply_sources`
  attribute at all, so every one of its agent turns is just tagged **[LLM]** (its only kind of
  reply) rather than left unlabeled. A "timeout" turn is also shown as **[LLM]** (it isn't a KG
  gap question) -- its actual message text is what tells you an OpenAI call timed out and names
  which step; see chat_sessions.ChatTimeoutError.
- For a `KgChatSession` (anything with a `gap_threshold` attribute), a "Gap sensitivity" slider
  lets `gap_threshold` be adjusted live, mid-conversation, instead of only at construction time --
  see `_on_gap_threshold_change()`. Not shown for a plain `ChatSession`, which has no such thing.
- Quitting -- the **Quit** button, a quit word, or the window manager's close button -- writes the
  conversation and a statistics summary out as timestamped JSON files (`save_session()` /
  `session_statistics()`) -- plus, for a `KgChatSession`, its turn-by-turn gap log
  (`chat_sessions.KgChatSession.turn_log`) as a third file -- and prints their paths, before
  tearing the window down.
- When `session.kg_address` points at a GraphDB repository (`.../repositories/<id>`), the window
  splits into two panes: the chat on the left (everything above), and a **graph panel** on the
  right drawing the activity the conversation is currently about as an actual node-link diagram
  -- the activity as one centered node, every (predicate, object) triple pushed for it as a
  labeled edge fanning out to its own node, except `rdfs:label` triples (the label value is
  already what the center node's own text shows, so repeating it as a separate
  "label -> <that same text>" node/edge would just be clutter), `gaf:denotedIn`/`denotedBy`
  triples (`GAF_PROVENANCE_PREDICATES`: pure extraction provenance -- which utterance span a
  fact came from -- not semantic content, and typically several per subject), and
  `sem:eventProperty`/`eps:contextProperty` triples (`GENERIC_ANCESTOR_PREDICATES`: generic
  ancestor properties every real role predicate is inferred under on a repository with
  RDFS/OWL reasoning enabled, which would otherwise duplicate every single edge already drawn
  under its own real predicate) -- none of these three is ever drawn as its own node -- rendered
  directly on a `tk.Canvas`, entirely in-window, no browser involved (see the graph-panel section
  below and `_render_graph()`). Every
  node is filled by its RDF namespace (`_namespace_of()`/`_node_fill_color()`): red for `n2mu`,
  blue for `gaf`, green for `grasp` (this project's own ontology namespaces -- see
  `NAMESPACE_COLORS`), a plain literal (not a URI at all) gray, and any other namespace one of
  `OTHER_NAMESPACE_PALETTE`'s colors, assigned the first time it's seen and kept for the life of
  the window -- a small legend under the activity dropdown shows what's what. A dropdown lists
  every activity mentioned so far (most recent first) so you can switch which one's drawn; an
  **"Open in GraphDB ↗"** button is still there for the *real*, fully interactive D3 view (drag
  nodes, expand further, ...) in the system's default browser when that's wanted -- same URL
  shape as GraphDB's own UI:
  `<base>/graphs-visualizations?uri=<activity>&role=context&repositoryId=<repo>`. Not built at
  all for a plain `ChatSession`, or a `kg_address` that isn't a GraphDB repository URL
  (`graphdb_base_and_repository()` returns `(None, None)` and the panel is simply skipped).
- The graph panel's **"Timeline"** button swaps the diagram for the patient's timeline
  (`cltl.plots.patient_timeline`, the same plot as in kg_catchup_intent_chat.ipynb): every
  activity and condition of `session.human` over the last `timeline_days` days (`run_gui()`'s
  argument, adjustable in the panel's **"Look back"** box), with what this
  chat added outlined, drawn to the panel's width and scrollable. It is redrawn after every reply
  and when the panel is resized, for as long as it is shown; **"Graph"** swaps the diagram back.
  Hovering over an activity or condition shows what it is and when it was the case; clicking it
  opens a window with its time roles, the utterances it was mentioned in and its roles, fetched
  from the KG, and an "Open in GraphDB" button.
- Two independent font-size sliders, both starting at `DEFAULT_FONT_SIZE` (16pt): **"Text size"**
  (always shown) scales the transcript/entry/buttons/status line together -- built on named
  `tkinter.font.Font` objects (`self.chat_font`/`chat_font_bold`/`chat_font_italic`) that every
  one of those widgets/tags references directly, so reconfiguring just their `size` live-resizes
  everything at once, already-inserted transcript text included, no re-insertion needed. The
  graph panel's own **"Font size"** slider (only when the panel exists) instead re-runs
  `_render_graph()` on its already-cached data at the new size -- canvas text items don't
  auto-resize the way Text-widget-tagged text does -- so this, like a resize, costs no network
  round-trip; node/center circle radii scale roughly *proportionally* with it (not by a small
  fixed add-on), so a node's label keeps roughly the same amount of room -- and wraps onto
  roughly the same number of lines -- at any size on the slider, instead of the circle staying
  about the same size while the text inside it keeps growing.

Usage (from a notebook, in place of `kg_session.run_interactive()`):
    from cltl.kg_chat.chat_sessions import KgChatSession
    from kg_chat_gui import run_gui

    kg_session = KgChatSession(chat=..., human=..., kg_address=..., ...)
    kg_turns = run_gui(kg_session)   # opens the window, blocks until it's closed

Talking to the graph/LLM happens on a background thread per turn (SPARQL pushes, gap lookups
and OpenAI calls can each take a few seconds -- occasionally longer, if a call hangs outright),
so the window stays responsive; only the resulting Tk widget updates are marshalled back onto
the main thread via `root.after()`, since Tkinter itself isn't thread-safe. The entry box is
never disabled while a reply is in flight, and a quit word (see `quit_words`, e.g. "bye") is
checked before anything else in `_on_send()` -- so the window always closes right away when you
say bye, even if the previous reply is still pending or never comes back. The "Quit" button next
to Send does the same thing (calls the same _on_close()) and, unlike Send, is never disabled
either -- a one-click way out that needs no typing. `_on_close()` calls `root.quit()` before
`root.destroy()`: destroy() alone tears down the widgets but doesn't reliably end a mainloop()
that IPython/Jupyter is driving or nesting, which left the window on screen and the notebook
cell hanging even after Quit was pressed.

Needs Tkinter (part of the Python standard library on most installs; on some Linux/pyenv
builds it needs a separate `python3-tk` / `tk-dev` package).
"""

import base64
import io
import json
import math
import re
import threading
import tkinter as tk
import urllib.parse
import urllib.request
import webbrowser
from collections import Counter
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, font as tkfont, scrolledtext, ttk

DEFAULT_QUIT_WORDS = ("quit", "exit", "goodbye", "bye", "stop")

# Where save_session() writes when run_gui()/ChatWindow aren't given an explicit save_dir --
# notebooks/chat_logs (this file's own directory), resolved from this file's own location so
# it's the same directory no matter what a notebook's CWD happens to be. Pass save_dir=None to
# either one to turn saving off entirely.
DEFAULT_SAVE_DIR = Path(__file__).resolve().parent / "chat_logs"

# Font size (points) both the transcript/entry/buttons and the graph diagram start at -- each
# adjustable afterwards via its own slider (see the "Text size"/"Font size" controls in
# ChatWindow.__init__()/_build_graph_panel()), independently of the other.
DEFAULT_FONT_SIZE = 16
CHAT_FONT_RANGE = (10, 28)   # (min, max) for the conversation's "Text size" slider
GRAPH_FONT_RANGE = (8, 24)  # (min, max) for the graph panel's "Font size" slider


# --------------------------------------------------------------------------- #
# Graph panel: querying + linking to GraphDB, dependency-free (urllib only --
# no rdflib/SPARQLWrapper, so this stays usable without any of KgChatSession's
# heavier dependencies; see the module docstring).
# --------------------------------------------------------------------------- #

# GRAPHDB_REPOSITORY_URL_PATTERN, graphdb_base_and_repository() and graphdb_visualization_url()
# live in cltl.kg_chat.graphdb_links, shared with cltl.diabetes.
from cltl.kg_chat.graphdb_links import (  # noqa: E402
    GRAPHDB_REPOSITORY_URL_PATTERN, graphdb_base_and_repository, graphdb_visualization_url,
)

LABEL_PREDICATE = "http://www.w3.org/2000/01/rdf-schema#label"
# gaf:denotedIn/denotedBy link a subject to the raw utterance-span(s) it was extracted from --
# cltl.brain's own provenance/bookkeeping, not semantic content (the same predicates
# kg_gap_finder.semantic_role_predicates() already excludes from gap-finding for the same
# reason). Excluded from the graph diagram too, alongside LABEL_PREDICATE -- see _render_graph().
GAF_NAMESPACE = "http://groundedannotationframework.org/gaf#"
GAF_PROVENANCE_PREDICATES = {GAF_NAMESPACE + "denotedIn", GAF_NAMESPACE + "denotedBy"}
# sem:eventProperty and eps:contextProperty are the SEM/episodic-awareness ontologies' own generic
# ANCESTOR properties: every real role predicate this project pushes (n2mu:agent, n2mu:location,
# ...) is rdfs:subPropertyOf sem:hasActor/hasPlace/hasTime etc. (see n2mu_sem_roles.py), which are
# themselves rdfs:subPropertyOf sem:eventProperty, and eps:contextProperty is declared
# owl:equivalentProperty to that same sem:eventProperty (see cltl.brain's own
# ontologies/integration.ttl). On a GraphDB repository with RDFS/OWL inference enabled, EVERY one
# of those real triples is therefore also materialized as an sem:eventProperty and an
# eps:contextProperty triple to the SAME object -- fetch_triples() has no way to tell an inferred
# triple from an asserted one, so without this exclusion the SAME (subject, object) pair draws as
# up to three near-identical edges/nodes (one real predicate, plus these two generic ones) instead
# of one. Excluded from the graph diagram alongside LABEL_PREDICATE/GAF_PROVENANCE_PREDICATES --
# see _render_graph().
GENERIC_ANCESTOR_PREDICATES = {
    "http://semanticweb.cs.vu.nl/2009/11/sem/eventProperty",
    "http://cltl.nl/episodicawareness/contextProperty",
}

# Groups of predicates that all express the SAME underlying role for a triple's OBJECT: the real
# n2mu: role predicate(s) this project's own extractor asserts, plus the one SEM-ontology
# superproperty n2mu_sem_roles.py's own ROLE_SUBPROPERTY_MAP declares each of them
# rdfs:subPropertyOf (duplicated here rather than imported -- see this module's own "plain
# urllib, no rdflib" design note above GRAPHDB_REPOSITORY_URL_PATTERN). Unlike
# GENERIC_ANCESTOR_PREDICATES's sem:eventProperty/eps:contextProperty (which carry no real
# information of their own and are always dropped outright), sem:hasActor/hasPlace/hasTime DO
# mean something -- so instead of excluding them, _merge_equivalent_edges() collapses each group
# down to just ONE edge per distinct object it shares with one of the group's own n2mu:
# predicates. Concretely: on a repository with RDFS/OWL inference enabled, a single
# `n2mu:agent -> "Jan"` triple is ALSO materialized as `sem:hasActor -> "Jan"` (agent_patient/
# participant/experiencer all the same way), and without merging, the diagram would draw two (or
# more) near-identical edges to "Jan" for what both really are the same one fact. Order within
# each tuple matters: the FIRST member actually present for a given object is what the merged
# edge is labeled with, so a real, specific n2mu: predicate is always shown in preference to its
# own generic sem: superproperty copy.
N2MU_NAMESPACE = "http://cltl.nl/leolani/n2mu/"
SEM_NAMESPACE = "http://semanticweb.cs.vu.nl/2009/11/sem/"
EDGE_EQUIVALENCE_GROUPS = (
    (N2MU_NAMESPACE + "agent", N2MU_NAMESPACE + "agent_patient", N2MU_NAMESPACE + "participant",
     N2MU_NAMESPACE + "experiencer", SEM_NAMESPACE + "hasActor"),
    (N2MU_NAMESPACE + "location", SEM_NAMESPACE + "hasPlace"),
    (N2MU_NAMESPACE + "time/dateTime", N2MU_NAMESPACE + "time/rangeTime",
     N2MU_NAMESPACE + "time/recurringTime", N2MU_NAMESPACE + "time/vagueTime",
     SEM_NAMESPACE + "hasTime"),
)

SPARQL_TIMEOUT = 8  # seconds -- fetch_triples() runs on a background thread, but shouldn't hang it forever.
# The timeline query aggregates over every activity of the human, so it gets longer.
TIMELINE_SPARQL_TIMEOUT = 30

# The timeline (see ChatWindow._toggle_timeline()): how many days back it shows by default, the
# periods its "Look back" box offers (None: everything in the KG), and the resolution it is drawn
# at -- the panel's width in pixels / TIMELINE_DPI is its width in inches.
TIMELINE_DAYS = 60
TIMELINE_PERIODS = (
    ("7 days", 7), ("14 days", 14), ("30 days", 30), ("60 days", 60), ("90 days", 90),
    ("6 months", 182), ("1 year", 365), ("everything", None),
)
TIMELINE_DPI = 100
# The resolution of a timeline saved as PNG (see ChatWindow._save_timeline()).
TIMELINE_SAVE_DPI = 200
TIMELINE_MIN_WIDTH_INCHES = 4.5

# Node-link diagram colors (see ChatWindow._render_graph()) -- picked to read clearly on the
# canvas's plain white background; not tied to any dark/light theming (this is a native desktop
# window, not a themeable web page).
GRAPH_BG = "#ffffff"
GRAPH_NODE_OUTLINE = "#241f31"      # one uniform outline for every node, regardless of fill
GRAPH_NODE_TEXT = "#ffffff"         # white reads cleanly on every color in NAMESPACE_COLORS/
                                     # OTHER_NAMESPACE_PALETTE/LITERAL_NODE_FILL below -- see
                                     # ChatWindow._node_fill_color()
GRAPH_EDGE_COLOR = "#9aa5b1"
GRAPH_EDGE_LABEL_COLOR = "#3d3846"  # deliberately NOT green -- green is reserved for "grasp"
                                    # namespace nodes below, so an edge label can't be misread
                                    # as itself indicating a namespace
GRAPH_PLACEHOLDER_TEXT = "#9aa5b1"

# Node fill color by RDF namespace (see _namespace_of()/ChatWindow._node_fill_color()) -- the
# three namespaces this project's own ontology actually uses for instance data
# (cltl.brain.infrastructure.rdf_builder._define_namespaces()), explicitly colored as asked.
NAMESPACE_COLORS = {
    "n2mu": "#c01c28",   # red   -- http://cltl.nl/leolani/n2mu/...        (activities/roles)
    "gaf": "#1a5fb4",    # blue  -- http://groundedannotationframework.org/gaf#...  (mentions)
    "grasp": "#26a269",  # green -- http://groundedannotationframework.org/grasp...  (attribution)
}
# Any OTHER namespace (e.g. http://cltl.nl/leolani/world/, http://cltl.nl/leolani/friends/, a
# plain rdf:/rdfs:/owl: URI, ...) gets one of these instead, assigned the first time it's seen
# and cached per-window (ChatWindow._namespace_colors) so it stays the SAME color for the life
# of the window, not just within one render.
OTHER_NAMESPACE_PALETTE = [
    "#9c6f16", "#813d9c", "#c64600", "#0e7a6f", "#63452c", "#a2734c", "#3d3846", "#865e3c",
]
LITERAL_NODE_FILL = "#5e5c64"  # a plain literal object (no URI/namespace at all, e.g. "the park")


def _namespace_of(uri: str):
    """The RDF namespace `uri` belongs to, as a short key for _node_fill_color() --
    None for a plain literal (not a URI at all). Checked by substring against the three
    namespaces this project's own ontology uses for instance data
    (cltl.brain.infrastructure.rdf_builder._define_namespaces()) -- "grasp" also covers its
    grasp/factuality, grasp/sentiment, grasp/emotion, grasp/level sub-namespaces, all sharing
    that one substring. Anything else falls back to the URI's own prefix (everything up to and
    including its last '/' or '#') as a distinct "other" namespace key, so two different other
    namespaces still get two different (cached, stable) colors from OTHER_NAMESPACE_PALETTE."""
    if not uri or "://" not in uri:
        return None
    lower = uri.lower()
    if "/n2mu/" in lower or lower.rstrip("/").endswith("/n2mu"):
        return "n2mu"
    if "/gaf#" in lower or "/gaf/" in lower:
        return "gaf"
    if "/grasp" in lower:  # grasp#, grasp/factuality#, grasp/sentiment#, grasp/emotion#, ...
        return "grasp"
    return uri.rsplit("#", 1)[0] if "#" in uri else uri.rsplit("/", 1)[0]


def fetch_triples(kg_address, subject_uri, timeout=SPARQL_TIMEOUT):
    """Every (predicate, object) triple with `subject_uri` as its subject -- one plain SPARQL
    SELECT over HTTP GET against `kg_address` (a GraphDB/RDF4J-style repository endpoint
    accepts SPARQL query results as JSON via a bare GET with an Accept header, no client library
    needed). Returns a sorted list of (predicate, object) tuples. Raises on a network or query
    error -- this talks to a live server that can be unreachable, slow, or return malformed
    results, so callers should catch broadly rather than assume it always succeeds."""
    query = f"SELECT ?p ?o WHERE {{ <{subject_uri}> ?p ?o }}"
    url = kg_address.rstrip("/") + "?" + urllib.parse.urlencode({"query": query})
    request = urllib.request.Request(url, headers={"Accept": "application/sparql-results+json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    rows = payload.get("results", {}).get("bindings", [])
    triples = [(row["p"]["value"], row["o"]["value"]) for row in rows]
    triples.sort()
    return triples


class SparqlEndpoint:
    """The one method of cltl.brain's LongTermMemory that
    cltl.plots.patient_timeline.fetch_timeline_entries() needs, over plain urllib like
    fetch_triples() -- so the timeline doesn't depend on the session having a brain of its own.
    POSTs the query, since the timeline query is too long to sit comfortably in a URL."""

    def __init__(self, kg_address, timeout=TIMELINE_SPARQL_TIMEOUT):
        self.kg_address = kg_address
        self.timeout = timeout

    def _submit_query(self, query):
        request = urllib.request.Request(
            self.kg_address.rstrip("/"), data=urllib.parse.urlencode({"query": query}).encode("utf-8"),
            headers={"Accept": "application/sparql-results+json",
                     "Content-Type": "application/x-www-form-urlencoded"},
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return payload.get("results", {}).get("bindings", [])


def _local_name(uri: str) -> str:
    """Human-ish tail of a URI (after the last '/' or '#'), for display when no rdfs:label is
    known yet. Mirrors prompts.response_processor.local_name() (deliberately duplicated, not
    imported -- kg_chat_gui.py otherwise has no dependency on src/cltl's sys.path setup; see the
    module docstring)."""
    if not uri:
        return uri
    return uri.rstrip("/").rsplit("/", 1)[-1].rsplit("#", 1)[-1] or uri


def _truncate(text: str, max_chars: int) -> str:
    """`text`, cut to at most `max_chars` characters with a trailing "…" if it was longer --
    used to keep a node-link diagram's labels from overrunning their node/canvas (see
    ChatWindow._render_graph()). The full value is always still visible via "Open in GraphDB ↗"
    or the plain triples this diagram is built from (fetch_triples())."""
    text = text if text is not None else ""
    return text if len(text) <= max_chars else text[: max_chars - 1].rstrip() + "…"


def _merge_equivalent_edges(triples):
    """Collapse every EDGE_EQUIVALENCE_GROUPS group down to one (predicate, object) edge per
    distinct object it shares with one of that group's own predicates -- see that constant's own
    docstring for why (an inferred sem:hasActor/hasPlace/hasTime triple duplicating a real
    n2mu:agent/location/time/* one to the same object). A triple whose predicate isn't in any
    group passes through unchanged. Preserves the ORIGINAL ordering: a merged edge is placed
    wherever its group+object pair was first seen among `triples`, so the diagram's edge order
    doesn't visibly reshuffle just because this ran.
    """
    group_by_predicate = {p: group for group in EDGE_EQUIVALENCE_GROUPS for p in group}
    clusters = {}  # (group, object) -> {"predicates": set(), "first_index": int}
    passthrough = []
    for index, (predicate, obj) in enumerate(triples):
        group = group_by_predicate.get(predicate)
        if group is None:
            passthrough.append((index, predicate, obj))
            continue
        cluster = clusters.setdefault((group, obj), {"predicates": set(), "first_index": index})
        cluster["predicates"].add(predicate)
    merged = [
        (cluster["first_index"], next(p for p in group if p in cluster["predicates"]), obj)
        for (group, obj), cluster in clusters.items()
    ]
    ordered = sorted(passthrough + merged, key=lambda item: item[0])
    return [(predicate, obj) for _, predicate, obj in ordered]


# --------------------------------------------------------------------------- #
# Saving the conversation + statistics on quit
# --------------------------------------------------------------------------- #

def session_statistics(session) -> dict:
    """Summarize a finished ChatSession/KgChatSession as a JSON-serializable dict.

    Every field beyond the turn counts is read defensively (getattr with a default), so this
    works for a plain `ChatSession` -- which has no reply_sources/annotations/kg_pushes/
    gap_threshold at all -- as well as a full `KgChatSession`; a key is simply absent when the
    session doesn't have the underlying attribute.

    Note this deliberately COUNTS `session.annotations` rather than including them: their
    "Output" holds raw SRLAnnotation Pydantic objects, which json.dump() can't serialize.
    """
    turns = list(getattr(session, "turns", None) or [])
    human = getattr(session, "human", None)
    human_turns = sum(1 for turn in turns if turn.get("speaker") == human)

    stats = {
        "chat": getattr(session, "chat", None),
        "human": human,
        "date": getattr(session, "date", None),
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "turns": {"total": len(turns), "human": human_turns, "agent": len(turns) - human_turns},
    }

    reply_sources = getattr(session, "reply_sources", None)
    if reply_sources is not None:
        counts = Counter(reply_sources)
        stats["agent_replies"] = {
            "total": len(reply_sources),
            "from_kg_gap": counts.get("gap", 0),
            "from_kg_answer": counts.get("kg_answer", 0),
            "from_llm": counts.get("default", 0),
            # "timeout" -- chat_sessions.ChatTimeoutError -- an OpenAI call this turn depended
            # on didn't respond in time; the human was asked to just try again.
            "timed_out": counts.get("timeout", 0),
        }

    for attr in ("kg_address", "gap_threshold"):
        if hasattr(session, attr):
            stats[attr] = getattr(session, attr)

    annotations = getattr(session, "annotations", None)
    if annotations is not None:
        stats["annotated_turns"] = len(annotations)

    kg_pushes = getattr(session, "kg_pushes", None)
    if kg_pushes is not None:
        stats["kg_pushes"] = {
            "count": len(kg_pushes),
            "capsules": sum((push or {}).get("capsules", 0) for push in kg_pushes),
        }

    asked_gap_keys = getattr(session, "_asked_gap_keys", None)
    if asked_gap_keys is not None:
        stats["gaps_asked"] = {
            "count": len(asked_gap_keys),
            "gaps": [{"subject": subject, "predicate": predicate}
                     for subject, predicate in sorted(asked_gap_keys)],
        }

    if hasattr(session, "_pending_confirmation"):
        pending = session._pending_confirmation
        # Truthy only if the session ended mid-confirmation, i.e. the agent asked "was that
        # you...?" and the window was closed before the human answered.
        stats["unanswered_confirmation"] = None if pending is None else {
            "subject": pending[0].get("subject"),
            "predicate": pending[0].get("predicate"),
            "question": pending[2],
        }

    return stats


def save_session(session, save_dir=DEFAULT_SAVE_DIR, prefix=None):
    """Write `session`'s turns and its session_statistics() to two timestamped JSON files under
    `save_dir` (created if needed), and -- for a KgChatSession, which has one -- its
    `turn_log` (see chat_sessions.KgChatSession's own docstring: one entry per turn listing what
    it pushed to the knowledge graph, what gap queries it ran, and which gap it selected) to a
    third. Returns their paths as (turns_path, stats_path, turn_log_path) -- turn_log_path is
    None for a plain ChatSession, which has no turn_log attribute at all.

    Timestamped rather than fixed names so quitting a second session in the same directory never
    silently clobbers the first one's transcript.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    base = prefix or f"chat{getattr(session, 'chat', '')}"
    base = re.sub(r"[^A-Za-z0-9_.-]", "_", str(base))
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    turns_path = save_dir / f"{base}_turns_{stamp}.json"
    stats_path = save_dir / f"{base}_stats_{stamp}.json"

    with open(turns_path, "w") as f:
        json.dump(list(getattr(session, "turns", None) or []), f, indent=2)
    with open(stats_path, "w") as f:
        json.dump(session_statistics(session), f, indent=2)

    turn_log = getattr(session, "turn_log", None)
    turn_log_path = None
    if turn_log is not None:
        turn_log_path = save_dir / f"{base}_gaplog_{stamp}.json"
        with open(turn_log_path, "w") as f:
            json.dump(turn_log, f, indent=2)

    return turns_path, stats_path, turn_log_path


class ChatWindow:
    """One Tk window wrapping a single ChatSession/KgChatSession. Build with the session, then
    call .run() (blocks in Tk's mainloop until the window is closed)."""

    def __init__(self, session, quit_words=DEFAULT_QUIT_WORDS, save_dir=DEFAULT_SAVE_DIR,
                 last_conversation_date=None, timeline_days=TIMELINE_DAYS):
        self.session = session
        # Marked on the timeline, see _toggle_timeline().
        self.last_conversation_date = last_conversation_date
        # How many days back the timeline shows, None for everything -- see _on_timeline_period().
        self._timeline_days = timeline_days
        self.quit_words = quit_words
        self.save_dir = save_dir  # None disables the save-on-quit (see _save_on_quit())
        self._busy = False   # a session.say() call is in flight on the background thread
        self._closed = False  # the window has been destroyed -- ignore any late callbacks

        # Only a GraphDB-backed KgChatSession gets a graph panel -- see the module docstring's
        # "graph panel" bullet and graphdb_base_and_repository().
        self._graphdb_base, self._graphdb_repo = graphdb_base_and_repository(getattr(session, "kg_address", None))
        self._show_graph_panel = self._graphdb_repo is not None
        # Graph-panel state, used only when _show_graph_panel -- see _apply_graph_update() et al.
        self._known_subject_uris = []   # most-recent-first, unique
        self._subject_labels = {}       # uri -> display label (rdfs:label if found, else _local_name())
        self._selected_subject_uri = None
        self._opened_subject_uris = set()  # uris already auto-opened in the browser this session
        self._namespace_colors = {}     # "other" namespace -> its assigned color, see _node_fill_color()
        self._graph_font_size = DEFAULT_FONT_SIZE  # adjustable independently of chat_font -- see below
        # Timeline state -- see _toggle_timeline() et al.
        self._timeline_visible = False
        self._timeline_entries = None   # the last fetch_timeline_entries() result
        self._timeline_image = None     # the tk.PhotoImage shown; Tk drops it unless referenced
        self._timeline_width = None     # the canvas width it was drawn for, in pixels
        self._timeline_resize_job = None
        self._sash_before_timeline = None  # where the sash was before the timeline widened the panel
        self._timeline_regions = []     # [(entry, (x0, y0, x1, y1)), ...] in image pixels, see _draw_timeline()
        self._timeline_tooltip = None   # the hover tooltip's Toplevel, see _show_timeline_tooltip()
        self._timeline_hovered = None   # the entry under the mouse

        self.root = tk.Tk()
        self.root.title(f"Leolani KG Chat — {session.human} ({session.date})")
        self.root.geometry("1040x600" if self._show_graph_panel else "640x560")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        # Named Font OBJECTS, not plain (family, size) tuples: every widget/tag below is
        # configured to reference these objects directly, so reconfiguring just THEIR size (see
        # _on_chat_font_size_change()) live-resizes everything that uses them -- the whole
        # transcript included, with no need to re-insert its already-written text.
        self.chat_font = tkfont.Font(family="Helvetica", size=DEFAULT_FONT_SIZE)
        self.chat_font_bold = tkfont.Font(family="Helvetica", size=DEFAULT_FONT_SIZE, weight="bold")
        self.chat_font_italic = tkfont.Font(family="Helvetica", size=DEFAULT_FONT_SIZE, slant="italic")

        if self._show_graph_panel:
            paned = ttk.PanedWindow(self.root, orient="horizontal")
            paned.pack(fill="both", expand=True)
            self._paned = paned  # its sash is moved to make room for the timeline
            chat_frame = tk.Frame(paned)
            graph_frame = tk.Frame(paned)
            paned.add(chat_frame, weight=3)
            paned.add(graph_frame, weight=2)
        else:
            chat_frame = self.root

        self.transcript = scrolledtext.ScrolledText(
            chat_frame, wrap="word", state="disabled", font=self.chat_font, padx=6, pady=6
        )
        self.transcript.pack(fill="both", expand=True, padx=8, pady=(8, 0))
        self.transcript.tag_config("human", foreground="#1a5fb4", font=self.chat_font_bold)
        self.transcript.tag_config("agent_kg", foreground="#2ec27e", font=self.chat_font_bold)
        self.transcript.tag_config("agent_llm", foreground="#c64600", font=self.chat_font_bold)
        self.transcript.tag_config("body", foreground="#1a1a1a", font=self.chat_font)

        # Adjustable independently of the graph panel's own "Font size" slider below -- see
        # _on_chat_font_size_change(). Always shown (not just for a KgChatSession), unlike the
        # gap-sensitivity slider right after it.
        size_frame = tk.Frame(chat_frame)
        size_frame.pack(fill="x", padx=10, pady=(6, 0))
        tk.Label(size_frame, text="Text size:", font=("Helvetica", 10)).pack(side="left")
        self.chat_font_value_label = tk.Label(
            size_frame, text=str(DEFAULT_FONT_SIZE), font=("Helvetica", 10), width=3, anchor="w"
        )
        self.chat_font_scale = tk.Scale(
            size_frame, from_=CHAT_FONT_RANGE[0], to=CHAT_FONT_RANGE[1], resolution=1, orient="horizontal",
            showvalue=False, command=self._on_chat_font_size_change,
        )
        self.chat_font_scale.set(DEFAULT_FONT_SIZE)
        self.chat_font_scale.pack(side="left", fill="x", expand=True, padx=(6, 6))
        self.chat_font_value_label.pack(side="left")

        # Only KgChatSession has a gap_threshold to adjust -- plain ChatSession has no such
        # thing, so the control simply isn't built for it (see _on_gap_threshold_change()).
        self.threshold_scale = None
        if hasattr(session, "gap_threshold"):
            threshold_frame = tk.Frame(chat_frame)
            threshold_frame.pack(fill="x", padx=10, pady=(6, 0))
            tk.Label(threshold_frame, text="Gap sensitivity:", font=("Helvetica", 10)).pack(side="left")
            self.threshold_value_label = tk.Label(
                threshold_frame, text=f"{session.gap_threshold:.2f}", font=("Helvetica", 10), width=4, anchor="w"
            )
            self.threshold_scale = tk.Scale(
                threshold_frame, from_=0.0, to=1.0, resolution=0.05, orient="horizontal",
                showvalue=False, command=self._on_gap_threshold_change,
            )
            self.threshold_scale.set(session.gap_threshold)
            self.threshold_scale.pack(side="left", fill="x", expand=True, padx=(6, 6))
            self.threshold_value_label.pack(side="left")

        self.status_label = tk.Label(
            chat_frame, text="", font=self.chat_font_italic, fg="#888888", anchor="w"
        )
        self.status_label.pack(fill="x", padx=10)

        entry_frame = tk.Frame(chat_frame)
        entry_frame.pack(fill="x", padx=8, pady=8)
        self.entry = tk.Entry(entry_frame, font=self.chat_font)
        self.entry.pack(side="left", fill="x", expand=True, ipady=4)
        self.entry.bind("<Return>", self._on_send)
        self.entry.focus_set()
        self.send_button = tk.Button(entry_frame, text="Send", font=self.chat_font, command=self._on_send)
        self.send_button.pack(side="left", padx=(6, 0))
        # Always enabled (unlike send_button, which is disabled while a reply is in flight) --
        # same as typing a quit word, just a click instead: an always-available way out even if
        # a reply never comes back. See _on_close()/quit_words.
        self.quit_button = tk.Button(entry_frame, text="Quit", font=self.chat_font, command=self._on_close)
        self.quit_button.pack(side="left", padx=(6, 0))

        if self._show_graph_panel:
            self._build_graph_panel(graph_frame)

        self._replay_existing_turns()

        # If `session` already had activity turns pushed before this window was built (e.g. a
        # notebook resuming an existing KgChatSession), prime the panel right away instead of
        # leaving it empty until the next turn -- one background fetch, same as a normal update.
        #
        # Starting that background thread is deferred via root.after(0, ...) rather than done
        # directly here: __init__() runs BEFORE run()'s root.mainloop() call, so a thread
        # started here can -- if fetch_triples() happens to return fast enough -- reach its own
        # self._schedule()'s root.after() call before mainloop() has actually started, which
        # Tkinter rejects ("main thread is not in main loop"); _schedule()'s blanket
        # `except RuntimeError: pass` then silently swallows that, so the panel would just never
        # get primed. root.after(0, ...) called from the MAIN thread, by contrast, is always
        # safe (queued regardless of whether mainloop() has started yet) and is guaranteed to
        # fire only once it has -- so starting the thread from inside that callback guarantees
        # mainloop() is already running by the time IT calls .after() later, from its own thread.
        if self._show_graph_panel:
            initial_uris = list(getattr(session, "last_subject_uris", None) or [])
            if initial_uris:
                self.root.after(0, lambda: threading.Thread(
                    target=self._initial_graph_fetch, args=(initial_uris,), daemon=True
                ).start())

    # ------------------------------------------------------------------- #
    # Rendering
    # ------------------------------------------------------------------- #

    def _replay_existing_turns(self):
        """Render any turns `session` already had before the window was built (e.g. from
        ChatSession.open_with()), tagged with the matching reply_sources entry where there is
        one. reply_sources holds one entry per agent turn produced by say() -- an open_with()
        turn (always turn index 0, if present) predates say() entirely and so has no entry."""
        reply_sources = list(getattr(self.session, "reply_sources", None) or [])
        agent_indices = [i for i, t in enumerate(self.session.turns) if t["speaker"] != self.session.human]
        if agent_indices and agent_indices[0] == 0:
            agent_indices = agent_indices[1:]  # the open_with() turn, if any -- no source for it
        source_by_index = dict(zip(agent_indices, reply_sources))
        for i, turn in enumerate(self.session.turns):
            self._append_turn(turn["speaker"], turn["utterance"], source_by_index.get(i))

    def _append_turn(self, speaker, utterance, source):
        """source is a chat_sessions.KgChatSession.reply_sources entry -- "gap" (KG-grounded),
        "kg_answer" (the human's question answered from the KG, see kg_question_answerer.py),
        "default" (LLM fallback), or None (a plain ChatSession has no reply_sources at all, or
        this is the human's own turn)."""
        self.transcript.configure(state="normal")
        if speaker == self.session.human:
            self.transcript.insert("end", f"{speaker}: ", "human")
        else:
            if source == "gap":
                tag, label = "agent_kg", "agent [KG]"
            elif source == "kg_answer":
                tag, label = "agent_kg", "agent [KG answer]"
            else:
                tag, label = "agent_llm", "agent [LLM]"
            self.transcript.insert("end", f"{label}: ", tag)
        self.transcript.insert("end", f"{utterance}\n\n", "body")
        self.transcript.configure(state="disabled")
        self.transcript.see("end")

    # ------------------------------------------------------------------- #
    # Sending a turn
    # ------------------------------------------------------------------- #

    def _on_send(self, event=None):
        utterance = self.entry.get().strip()
        if not utterance:
            return
        self.entry.delete(0, "end")

        # Checked first, and independent of _busy: a reply already in flight (SPARQL/OpenAI can
        # each take a while, occasionally hang outright) used to leave the whole window stuck --
        # the entry box got disabled until that call returned, so there was no way to even type
        # "bye" to get out. The entry box is never disabled (see below), so this always runs.
        if utterance.lower() in self.quit_words:
            self._on_close()
            return

        if self._busy:
            self.status_label.configure(text="still waiting on the previous reply… (you can still type \"bye\" to quit)")
            return

        self._append_turn(self.session.human, utterance, None)
        self._busy = True
        self.send_button.configure(state="disabled")
        self.status_label.configure(text="agent is thinking…")
        threading.Thread(target=self._get_reply, args=(utterance,), daemon=True).start()

    def _get_reply(self, utterance):
        """Runs off the main thread: session.say() does the SPARQL push, KG gap lookup and
        LLM call(s), any of which can take a few seconds. Only schedules its result back onto
        the main thread (via root.after) instead of touching Tk widgets directly here."""
        try:
            self.session.say(utterance)
        except Exception as exc:  # surfaced in the window instead of silently dying in the thread
            self._schedule(self._on_reply_error, exc)
            return
        # Also runs on THIS background thread (not the main one): it's a network round-trip to
        # GraphDB, same reasoning as session.say() itself. graph_update is None when there's no
        # graph panel at all (_refresh_graph_data() checks _show_graph_panel first).
        try:
            graph_update = self._refresh_graph_data()
        except Exception:
            graph_update = None  # a graph-panel hiccup must never break the chat turn itself
        self._schedule(self._on_reply_done, graph_update)

    def _schedule(self, callback, *args):
        """root.after(), but a no-op once the window has been closed -- e.g. the human typed
        "bye" while a reply was still in flight on the background thread; that reply can still
        land after self.root has been destroyed, and .after() on a destroyed root raises."""
        if self._closed:
            return
        try:
            self.root.after(0, callback, *args)
        except RuntimeError as exc:
            if "main loop" in str(exc):
                # Not the "window closed" case this except clause exists for -- a background
                # thread called this before root.mainloop() had actually started (Tkinter
                # rejects .after() from a non-main thread until it has). Should no longer
                # happen -- see the root.after(0, lambda: threading.Thread(...))) wrapper around
                # _initial_graph_fetch()'s thread start in __init__ -- but surfaced loudly
                # rather than silently dropped if it ever does, since it isn't the benign,
                # expected case below.
                print(f"[kg_chat_gui] dropped a scheduled update -- {exc}")
            # else: window closed in the (unlikely) gap between the check above and this call

    def _on_reply_done(self, graph_update=None):
        if self._closed:
            return
        agent_turn = self.session.turns[-1]
        reply_sources = getattr(self.session, "reply_sources", None)
        source = reply_sources[-1] if reply_sources else None
        self._append_turn(agent_turn["speaker"], agent_turn["utterance"], source)
        self._apply_graph_update(graph_update)
        if self._show_memory():
            pass  # the timeline is being drawn already
        elif self._timeline_visible:
            self._refresh_timeline()
        if getattr(self.session, "finished", False):
            # A session that ends the conversation itself (cltl.baseline.llm_baseline's
            # BaselineConversation): no more input, only Quit.
            self._busy = False
            self.send_button.configure(state="disabled")
            self.entry.configure(state="disabled")
            self.status_label.configure(text="The conversation has ended -- press Quit to close the window.")
            return
        self._ready_for_input()

    def _show_memory(self) -> bool:
        """For a session that finds out who it is talking to during the chat (e.g.
        name_first_session.NameFirstCatchUpSession): once it has looked up what the knowledge
        graph remembers of that person -- it then has a `last_conversation_date` -- name them in
        the title and show their timeline, with the last conversation marked. True if it did."""
        memory_date = getattr(self.session, "last_conversation_date", None)
        if memory_date is None or memory_date == self.last_conversation_date:
            return False
        self.last_conversation_date = memory_date
        self.root.title(f"Leolani KG Chat — {self.session.human} ({self.session.date})")
        if not self._show_graph_panel:
            return False
        if self._timeline_visible:
            self._refresh_timeline()
        else:
            self._toggle_timeline()
        return True

    def _on_reply_error(self, exc):
        if self._closed:
            return
        self.status_label.configure(text=f"error getting a reply: {exc}")
        self._ready_for_input(clear_status=False)

    def _ready_for_input(self, clear_status=True):
        self._busy = False
        if clear_status:
            self.status_label.configure(text="")
        self.send_button.configure(state="normal")
        self.entry.focus_set()

    # ------------------------------------------------------------------- #
    # Live font-size control -- the conversation (see __init__'s "Text size" slider). The
    # graph's own, independent "Font size" slider is _on_graph_font_size_change(), below.
    # ------------------------------------------------------------------- #

    def _on_chat_font_size_change(self, value_str):
        """Scale `command` callback for the "Text size" slider. Reconfiguring chat_font/
        chat_font_bold/chat_font_italic's `size` is enough on its own -- every widget and every
        transcript tag was built referencing these Font OBJECTS (not plain (family, size)
        tuples), so Tk resizes all of them, already-inserted transcript text included, with no
        need to touch the Text widget's content directly."""
        size = int(float(value_str))
        self.chat_font.configure(size=size)
        self.chat_font_bold.configure(size=size)
        self.chat_font_italic.configure(size=size)
        self.chat_font_value_label.configure(text=str(size))

    # ------------------------------------------------------------------- #
    # Live gap_threshold control (KgChatSession only -- see __init__)
    # ------------------------------------------------------------------- #

    def _on_gap_threshold_change(self, value_str):
        """Scale `command` callback: fires on every drag tick with the slider's new value as a
        string. Updates session.gap_threshold directly -- kg_gap_finder.analyze() reads it fresh
        on every query (KgChatSession._fetch_gap_queue()), so this takes effect immediately for
        any *new* query. Also drops any already-cached per-instance gap queues
        (KgChatSession._gap_queues), which were fetched at the OLD threshold: without this, the
        new sensitivity would only kick in once whatever gaps happened to already be queued for
        an activity finished draining on their own, rather than right away."""
        value = float(value_str)
        self.session.gap_threshold = value
        self.threshold_value_label.configure(text=f"{value:.2f}")
        gap_queues = getattr(self.session, "_gap_queues", None)
        if gap_queues is not None:
            gap_queues.clear()

    # ------------------------------------------------------------------- #
    # Graph panel (GraphDB-backed KgChatSession only -- see __init__)
    #
    # Drawn as an actual node-link diagram, in-window, on a tk.Canvas (see _render_graph()) --
    # the activity as one centered node, every triple pushed for it as a labeled edge to its own
    # object node. This isn't GraphDB's own interactive D3 force-graph (Tkinter has no
    # embeddable browser/JS engine to reproduce that), but it IS a real, drawn graph, not text --
    # "Open in GraphDB ↗" is there for the real thing (drag nodes, expand further, ...) in a
    # browser tab whenever that's wanted instead.
    # ------------------------------------------------------------------- #

    def _build_graph_panel(self, graph_frame):
        """Build every widget in the right-hand graph panel. Only called when
        _show_graph_panel is True (see __init__)."""
        tk.Label(graph_frame, text="Knowledge Graph", font=("Helvetica", 12, "bold")).pack(
            anchor="w", padx=8, pady=(8, 4)
        )

        # Every activity mentioned so far, most-recent-first (see _known_subject_uris) --
        # picking one switches which activity's diagram/link the rest of the panel shows.
        self._activity_var = tk.StringVar()
        self.activity_combo = ttk.Combobox(graph_frame, textvariable=self._activity_var, state="readonly")
        self.activity_combo.pack(fill="x", padx=8)
        self.activity_combo.bind("<<ComboboxSelected>>", self._on_activity_selected)

        link_frame = tk.Frame(graph_frame)
        link_frame.pack(fill="x", padx=8, pady=(6, 0))
        self.open_graph_button = tk.Button(
            link_frame, text="Open in GraphDB ↗", command=self._open_selected_in_browser, state="disabled"
        )
        self.open_graph_button.pack(side="left")
        self.timeline_button = tk.Button(link_frame, text="Timeline", command=self._toggle_timeline)
        self.timeline_button.pack(side="left", padx=(6, 0))
        # Off by default -- opening a new browser tab for every freshly-mentioned activity,
        # unasked, would otherwise interrupt whatever else the browser is doing mid-conversation.
        self.auto_open_var = tk.BooleanVar(value=False)
        tk.Checkbutton(
            link_frame, text="auto-open new activities", variable=self.auto_open_var
        ).pack(side="left", padx=(10, 0))

        # Adjustable independently of the conversation's own "Text size" slider (see __init__) --
        # redraws the SAME cached data at the new size (_on_graph_font_size_change()), no re-fetch.
        graph_size_frame = tk.Frame(graph_frame)
        graph_size_frame.pack(fill="x", padx=8, pady=(6, 0))
        tk.Label(graph_size_frame, text="Font size:", font=("Helvetica", 10)).pack(side="left")
        self.graph_font_value_label = tk.Label(
            graph_size_frame, text=str(DEFAULT_FONT_SIZE), font=("Helvetica", 10), width=3, anchor="w"
        )
        self.graph_font_scale = tk.Scale(
            graph_size_frame, from_=GRAPH_FONT_RANGE[0], to=GRAPH_FONT_RANGE[1], resolution=1,
            orient="horizontal", showvalue=False, command=self._on_graph_font_size_change,
        )
        self.graph_font_scale.set(DEFAULT_FONT_SIZE)
        self.graph_font_scale.pack(side="left", fill="x", expand=True, padx=(6, 6))
        self.graph_font_value_label.pack(side="left")

        # What each node color means (see _node_fill_color()) -- a small swatch + label per
        # fixed namespace, plus one entry noting that any other namespace still gets its own
        # (just not individually listed here, since that set is open-ended and discovered live).
        legend_frame = tk.Frame(graph_frame)
        legend_frame.pack(fill="x", padx=8, pady=(4, 0))
        for name, color in (
            ("n2mu", NAMESPACE_COLORS["n2mu"]), ("gaf", NAMESPACE_COLORS["gaf"]),
            ("grasp", NAMESPACE_COLORS["grasp"]), ("other", OTHER_NAMESPACE_PALETTE[0]),
        ):
            tk.Label(legend_frame, text="  ", background=color, relief="solid", borderwidth=1).pack(
                side="left", padx=(0, 2)
            )
            tk.Label(legend_frame, text=name, font=("Helvetica", 8)).pack(side="left", padx=(0, 8))

        # State the diagram is drawn from -- kept around so _on_canvas_resize()/a font-size
        # change can redraw without a network round-trip when nothing but the size changed.
        self._graph_center_label = None
        self._graph_center_uri = None
        self._graph_triples = []

        self.graph_canvas = tk.Canvas(graph_frame, background=GRAPH_BG, highlightthickness=0)
        self.graph_canvas.pack(fill="both", expand=True, padx=8, pady=8)
        self.graph_canvas.bind("<Configure>", self._on_canvas_resize)
        self._render_graph(None, None, [])  # the "(nothing pushed yet)" placeholder

        # Shown instead of graph_canvas while the timeline is (see _toggle_timeline()): the plot
        # as one image on a canvas, scrolled vertically since it is taller than the panel, and
        # horizontally when the panel is narrower than TIMELINE_MIN_WIDTH_INCHES.
        self.timeline_frame = tk.Frame(graph_frame)
        # A preset period or a number of days typed in (see _on_timeline_period()); only redraws
        # the entries already fetched, which cover everything in the KG.
        period_frame = tk.Frame(self.timeline_frame)
        period_frame.pack(side="top", fill="x", pady=(0, 4))
        tk.Label(period_frame, text="Look back:", font=("Helvetica", 10)).pack(side="left")
        self._timeline_period_var = tk.StringVar(value=self._timeline_period_label(self._timeline_days))
        self.timeline_period_combo = ttk.Combobox(
            period_frame, textvariable=self._timeline_period_var, width=12,
            values=[label for label, _ in TIMELINE_PERIODS],
        )
        self.timeline_period_combo.pack(side="left", padx=(6, 0))
        self.timeline_period_combo.bind("<<ComboboxSelected>>", self._on_timeline_period)
        self.timeline_period_combo.bind("<Return>", self._on_timeline_period)
        tk.Label(period_frame, text="(or a number of days)", font=("Helvetica", 9),
                 fg="#888888").pack(side="left", padx=(6, 0))
        self.timeline_save_button = tk.Button(period_frame, text="Save…", command=self._save_timeline)
        self.timeline_save_button.pack(side="right")
        self.timeline_canvas = tk.Canvas(self.timeline_frame, background=GRAPH_BG, highlightthickness=0)
        timeline_yscroll = ttk.Scrollbar(self.timeline_frame, orient="vertical",
                                         command=self.timeline_canvas.yview)
        timeline_xscroll = ttk.Scrollbar(self.timeline_frame, orient="horizontal",
                                         command=self.timeline_canvas.xview)
        self.timeline_canvas.configure(yscrollcommand=timeline_yscroll.set,
                                       xscrollcommand=timeline_xscroll.set)
        timeline_yscroll.pack(side="right", fill="y")
        timeline_xscroll.pack(side="bottom", fill="x")
        self.timeline_canvas.pack(side="left", fill="both", expand=True)
        self.timeline_canvas.bind("<Configure>", self._on_timeline_resize)
        self.timeline_canvas.bind("<MouseWheel>", self._on_timeline_scroll)
        self.timeline_canvas.bind("<Motion>", self._on_timeline_motion)
        self.timeline_canvas.bind("<Leave>", lambda event: self._set_timeline_hover(None))
        self.timeline_canvas.bind("<Button-1>", self._on_timeline_click)

        self.graph_status_label = tk.Label(
            graph_frame, text="", font=("Helvetica", 9, "italic"), fg="#888888", anchor="w"
        )
        self.graph_status_label.pack(fill="x", padx=8, pady=(0, 8))

    def _refresh_graph_data(self):
        """Runs on the background thread that just ran session.say() (called from _get_reply(),
        right after it returns): reads session.last_subject_uris (see chat_sessions.KgChatSession)
        and fetches the triples for whichever activity should now be shown -- the newest one
        that appeared this turn if any, else whatever was already selected. Returns a payload
        dict for _apply_graph_update() to render on the main thread, or None if there's no graph
        panel to update at all."""
        if not self._show_graph_panel:
            return None
        new_uris = list(getattr(self.session, "last_subject_uris", None) or [])
        selected = new_uris[0] if new_uris else self._selected_subject_uri
        triples, error = [], None
        if selected:
            try:
                triples = fetch_triples(self.session.kg_address, selected)
            except Exception as exc:
                error = str(exc)
        return {"new_uris": new_uris, "selected_uri": selected, "triples": triples, "error": error}

    def _initial_graph_fetch(self, uris):
        """Like _refresh_graph_data(), but for priming the panel from __init__ when `session`
        already had activities pushed before this window was built -- runs on its own background
        thread (started in __init__), not the reply-handling one."""
        selected = uris[0]
        try:
            triples, error = fetch_triples(self.session.kg_address, selected), None
        except Exception as exc:
            triples, error = [], str(exc)
        payload = {"new_uris": uris, "selected_uri": selected, "triples": triples, "error": error}
        self._schedule(self._apply_graph_update, payload)

    def _apply_graph_update(self, payload):
        """Main-thread renderer for a _refresh_graph_data()/_initial_graph_fetch()/
        _on_activity_selected() payload: updates the known-activities list, the selected
        activity's label and triples, and (if enabled) auto-opens the browser for any activity
        in `payload["new_uris"]` never auto-opened before this session. `payload` is None when
        there's no graph panel (see _refresh_graph_data()) -- a no-op in that case."""
        if not payload:
            return
        for uri in payload["new_uris"]:
            if uri not in self._known_subject_uris:
                self._known_subject_uris.insert(0, uri)

        selected = payload["selected_uri"]
        if selected:
            if selected not in self._known_subject_uris:
                self._known_subject_uris.insert(0, selected)
            # Prefer the subject's own rdfs:label (present among its triples) over a raw URI. An
            # activity can also carry its own id as a label (a later, phrase-less reference to it
            # was pushed with the id as its label), so a label equal to the id is skipped.
            label = next((o for p, o in payload["triples"]
                          if p == LABEL_PREDICATE and o != _local_name(selected)), None)
            self._subject_labels[selected] = label or self._subject_labels.get(selected) or _local_name(selected)
            self._selected_subject_uri = selected
            self._render_graph(self._subject_labels[selected], selected, payload["triples"])

        self._refresh_activity_combo()
        self.graph_status_label.configure(
            text=f"couldn't refresh: {payload['error']}" if payload["error"] else ""
        )

        if self.auto_open_var.get():
            for uri in payload["new_uris"]:
                if uri not in self._opened_subject_uris:
                    self._opened_subject_uris.add(uri)
                    self._open_in_browser(uri)

    def _refresh_activity_combo(self):
        """Sync the activity dropdown's entries/selection to _known_subject_uris/_subject_labels,
        and enable/disable the Open-in-GraphDB button to match whether anything is selected."""
        self.activity_combo["values"] = [self._display_label(uri) for uri in self._known_subject_uris]
        if self._selected_subject_uri in self._known_subject_uris:
            self.activity_combo.current(self._known_subject_uris.index(self._selected_subject_uri))
        self.open_graph_button.configure(state="normal" if self._selected_subject_uri else "disabled")

    def _display_label(self, uri):
        """An activity's label with its unique id, e.g. "headache (chat1796648859.1)": two
        activities can have the same label. Just the id when it has no label of its own."""
        activity_id = _local_name(uri)
        label = self._subject_labels.get(uri)
        return f"{label} ({activity_id})" if label and label != activity_id else activity_id

    def _on_canvas_resize(self, event=None):
        """<Configure> handler: the graph pane was resized (dragging the PanedWindow's sash, or
        the whole window) -- redraw the SAME data at the new size. No network round-trip, so
        this is cheap enough to just redo on every resize event rather than debouncing it.
        Passes the event's own width/height straight through rather than letting _render_graph()
        query winfo_width()/winfo_height() itself -- see there for why that matters here."""
        self._render_graph(
            self._graph_center_label, self._graph_center_uri, self._graph_triples,
            width=event.width if event else None, height=event.height if event else None,
        )

    def _on_graph_font_size_change(self, value_str):
        """Scale `command` callback for the graph panel's own "Font size" slider -- independent
        of the conversation's "Text size" one (_on_chat_font_size_change()). Unlike that one,
        canvas text items don't live-resize themselves when a Font object is reconfigured the
        way Text-widget-tagged text does, so this just re-runs _render_graph() on the already-
        cached data (self._graph_center_label/_uri/_triples) -- no network round-trip, same as
        a resize."""
        self._graph_font_size = int(float(value_str))
        self.graph_font_value_label.configure(text=str(self._graph_font_size))
        self._render_graph(self._graph_center_label, self._graph_center_uri, self._graph_triples)

    def _node_fill_color(self, uri_or_literal):
        """The fill color for one graph node, by RDF namespace (_namespace_of()) -- the fixed
        red/blue/green NAMESPACE_COLORS for n2mu/gaf/grasp, LITERAL_NODE_FILL for a plain
        literal (no URI at all, e.g. "the park"), and a color from OTHER_NAMESPACE_PALETTE for
        any other namespace -- assigned the first time that namespace is seen and cached in
        self._namespace_colors, so it stays the SAME color for the rest of this window's life,
        not just this one render."""
        namespace = _namespace_of(uri_or_literal)
        if namespace is None:
            return LITERAL_NODE_FILL
        if namespace in NAMESPACE_COLORS:
            return NAMESPACE_COLORS[namespace]
        if namespace not in self._namespace_colors:
            self._namespace_colors[namespace] = OTHER_NAMESPACE_PALETTE[
                len(self._namespace_colors) % len(OTHER_NAMESPACE_PALETTE)
            ]
        return self._namespace_colors[namespace]

    def _render_graph(self, center_label, center_uri, triples, width=None, height=None):
        """Draw `triples` (a fetch_triples() result -- (predicate, object) tuples for the
        activity `center_uri`, labeled `center_label`) as a node-link diagram on
        self.graph_canvas: the activity as one node at the center, one labeled edge per triple
        fanning out to that triple's object as its own node, arranged evenly around a circle.
        This is a real, drawn graph -- not GraphDB's own interactive D3 force-graph (see this
        section's own comment above for why not), but genuinely a picture of the graph, not
        text. Every node is filled by its own RDF namespace's color (_node_fill_color()).
        Node/center circle radii (node_r/center_r, below) scale roughly proportionally with
        self._graph_font_size, not by a small fixed add-on -- so a label keeps roughly the same
        amount of room, and wraps onto roughly the same number of lines, at any font size rather
        than the circle staying about the same size while the text inside it keeps growing.

        Remembers (center_label, center_uri, triples) in self._graph_center_label/_uri/
        self._graph_triples so _on_canvas_resize()/_on_graph_font_size_change() can redraw the
        same data at a new canvas size or font size with no re-fetch.

        `width`/`height` are normally omitted (read from the canvas's own current size instead)
        -- callers only pass them from within a <Configure> handler (see _on_canvas_resize()),
        using that event's own width/height instead of re-querying winfo_width()/winfo_height().
        That distinction matters: querying them via canvas.update_idletasks() from INSIDE a
        <Configure> handler can synchronously re-enter that same handler (Tk processing the very
        geometry event that's still being handled), which used to double up every item this
        drew -- each nested call correctly cleared the canvas, but then BOTH the inner and the
        resumed outer call went on to redraw the same diagram on top of each other.
        """
        self._graph_center_label = center_label
        self._graph_center_uri = center_uri
        self._graph_triples = triples

        # rdfs:label triples aren't drawn as their own peripheral node/edge: the label value is
        # already what the CENTER node's own text shows (see _apply_graph_update()'s
        # LABEL_PREDICATE lookup for center_label), so drawing "label -> <that same text>" again
        # as a separate edge/node would just repeat, on screen, exactly what the center node
        # already says. A subject can also legitimately have SEVERAL rdfs:label triples (e.g.
        # one per turn that introduced a new phrase for the same activity -- see
        # prompts.response_processor._label_for_subject()'s own docstring), which would
        # otherwise draw as several near-duplicate peripheral nodes.
        #
        # gaf:denotedIn/denotedBy (GAF_PROVENANCE_PREDICATES) are excluded for a similar reason:
        # pure extraction provenance (which utterance span a fact came from), not semantic
        # content, and typically several per subject -- one per turn that ever mentioned it --
        # so drawing them would clutter the diagram with utterance-span nodes nobody asked about.
        #
        # sem:eventProperty/eps:contextProperty (GENERIC_ANCESTOR_PREDICATES) are excluded for yet
        # another reason: on a repository with inference enabled, these are the same object every
        # real role predicate already draws an edge for, just materialized again under a generic
        # ancestor property -- drawing them too would duplicate every single edge in the diagram.
        #
        # sem:hasActor/hasPlace/hasTime are a related but different case: unlike the two generic
        # ancestors above they DO carry real meaning, so rather than dropping them outright,
        # _merge_equivalent_edges() (see EDGE_EQUIVALENCE_GROUPS) collapses each one down to a
        # single edge with whichever real n2mu: role predicate (agent/agent_patient/participant/
        # experiencer, location, or one of the four time/* variants) shares the SAME object --
        # inference otherwise materializes both to that object, which would draw as two (or more)
        # near-identical edges for what both really are the same one fact.
        drawable_triples = _merge_equivalent_edges([
            (p, o) for p, o in triples
            if p != LABEL_PREDICATE
            and p not in GAF_PROVENANCE_PREDICATES
            and p not in GENERIC_ANCESTOR_PREDICATES
        ])

        # Node/text sizes all scale off the one "Font size" slider value. Node/center radii scale
        # roughly PROPORTIONALLY with it (not by a small fixed add-on) -- a fixed add-on barely
        # grows the circle at all across the slider's range, while the text drawn inside it keeps
        # getting bigger, so it wraps onto more and more lines the higher the slider goes. Scaling
        # the radius with font_size instead keeps roughly the same amount of text fitting per line
        # (and thus about the same number of wrapped lines) at any size on the slider.
        font_size = self._graph_font_size
        center_font = font_size
        node_font = max(6, font_size - 2)
        edge_font = max(6, font_size - 6)
        node_r = max(24, round(font_size * 1.8))
        center_r = max(32, round(font_size * 2.4))

        canvas = self.graph_canvas
        canvas.delete("all")
        if width is None or height is None:
            width, height = canvas.winfo_width(), canvas.winfo_height()
        if width <= 1 or height <= 1:
            # Not actually mapped/sized yet (e.g. called from _build_graph_panel() before the
            # window has done its first layout pass) -- fall back to a sane default so the
            # placeholder/first draw isn't degenerate; a real <Configure> event follows shortly
            # after and redraws at the true size anyway.
            width, height = 380, 380
        cx, cy = width / 2, height / 2

        if center_label is None:
            canvas.create_text(
                cx, cy, text="(nothing pushed to the knowledge graph yet)",
                fill=GRAPH_PLACEHOLDER_TEXT, font=("Helvetica", node_font, "italic"), width=width - 40,
            )
            return

        canvas.create_oval(
            cx - center_r, cy - center_r, cx + center_r, cy + center_r,
            fill=self._node_fill_color(center_uri), outline=GRAPH_NODE_OUTLINE, width=2,
        )
        canvas.create_text(
            cx, cy, text=_truncate(center_label, 40), fill=GRAPH_NODE_TEXT,
            font=("Helvetica", center_font, "bold"), width=center_r * 1.9, justify="center",
        )
        # The activity's unique id, below the center node's label: the label alone can be the
        # same for several activities.
        if center_uri and _local_name(center_uri) != center_label:
            canvas.create_text(
                cx, cy + center_r + 4, text=_local_name(center_uri), anchor="n",
                fill=GRAPH_EDGE_LABEL_COLOR, font=("Helvetica", edge_font),
            )

        if not drawable_triples:
            canvas.create_text(
                cx, cy + center_r + 20, text="(no triples yet for this activity)",
                fill=GRAPH_PLACEHOLDER_TEXT, font=("Helvetica", edge_font, "italic"), width=width - 40,
            )
            return

        n = len(drawable_triples)
        # The layout radius (distance from the center node to each peripheral one) grows with
        # center_r/node_r too, not just the canvas size -- otherwise bigger nodes (a higher font
        # size) would start crowding/overlapping each other and clipping off the canvas edge
        # instead of just having more text room individually.
        radius = max(100, min(width, height) / 2 - center_r - node_r - 20)
        for i, (predicate, obj) in enumerate(drawable_triples):
            angle = (2 * math.pi * i / n) - (math.pi / 2)  # start straight up, go clockwise
            dx, dy = math.cos(angle), math.sin(angle)
            nx = cx + radius * dx
            ny = cy + radius * dy

            # Clipped to each node's own boundary (center_r/node_r out from its center), not the
            # node centers themselves -- the center node's circle is drawn BEFORE this line, so a
            # line running all the way to (cx, cy) would be painted on top of it, visibly cutting
            # into the node instead of stopping at its edge.
            edge_x0, edge_y0 = cx + center_r * dx, cy + center_r * dy
            edge_x1, edge_y1 = nx - node_r * dx, ny - node_r * dy
            canvas.create_line(edge_x0, edge_y0, edge_x1, edge_y1, fill=GRAPH_EDGE_COLOR, width=1.5)
            mx, my = (cx + nx) / 2, (cy + ny) / 2
            canvas.create_text(
                mx, my, text=_truncate(_local_name(predicate), 18), fill=GRAPH_EDGE_LABEL_COLOR,
                font=("Helvetica", edge_font, "italic"),
            )

            canvas.create_oval(
                nx - node_r, ny - node_r, nx + node_r, ny + node_r,
                fill=self._node_fill_color(obj), outline=GRAPH_NODE_OUTLINE, width=1.5,
            )
            canvas.create_text(
                nx, ny, text=_truncate(_local_name(obj), 22), fill=GRAPH_NODE_TEXT,
                font=("Helvetica", node_font), width=node_r * 2.0, justify="center",
            )

    def _on_activity_selected(self, event=None):
        """Combobox <<ComboboxSelected>> handler: the human picked a different activity from the
        dropdown. Fetching its triples is a network call, so it's dispatched to its own
        background thread rather than run inline here on the UI thread."""
        index = self.activity_combo.current()
        if index < 0 or index >= len(self._known_subject_uris):
            return
        uri = self._known_subject_uris[index]
        self._selected_subject_uri = uri
        self.open_graph_button.configure(state="normal")
        threading.Thread(target=self._fetch_and_show, args=(uri,), daemon=True).start()

    def _fetch_and_show(self, uri):
        """Background-thread half of _on_activity_selected(). new_uris is deliberately [] here
        -- switching the dropdown to an already-known activity must not re-trigger auto-open or
        reorder the "most recent" list, both of which are only for genuinely new activities."""
        try:
            triples, error = fetch_triples(self.session.kg_address, uri), None
        except Exception as exc:
            triples, error = [], str(exc)
        payload = {"new_uris": [], "selected_uri": uri, "triples": triples, "error": error}
        self._schedule(self._apply_graph_update, payload)

    # ------------------------------------------------------------------- #
    # Timeline -- the patient's activities and conditions over time, shown in the graph panel
    # instead of the diagram (see the module docstring's "Timeline" bullet).
    # ------------------------------------------------------------------- #

    def _toggle_timeline(self):
        """"Timeline"/"Graph" button: swap the diagram for the timeline, or back."""
        self._timeline_visible = not self._timeline_visible
        if self._timeline_visible:
            self._widen_for_timeline()
            self.graph_canvas.pack_forget()
            self.timeline_frame.pack(fill="both", expand=True, padx=8, pady=8, before=self.graph_status_label)
            self.timeline_button.configure(text="Graph")
            self._refresh_timeline()
        else:
            self.timeline_frame.pack_forget()
            if self._sash_before_timeline is not None:
                self._paned.sashpos(0, self._sash_before_timeline)
                self._sash_before_timeline = None
            self.graph_canvas.pack(fill="both", expand=True, padx=8, pady=8, before=self.graph_status_label)
            self.timeline_button.configure(text="Timeline")
            self.graph_status_label.configure(text="")

    def _widen_for_timeline(self):
        """Move the sash so the panel is wide enough for the timeline at its minimum width,
        while leaving the chat at least a third of the window; _toggle_timeline() moves it back."""
        total = self._paned.winfo_width()
        sash = self._paned.sashpos(0)
        # The plot, plus the panel's padding and the vertical scrollbar.
        wanted = int(TIMELINE_MIN_WIDTH_INCHES * TIMELINE_DPI) + 40
        if total - sash < wanted:
            self._sash_before_timeline = sash
            self._paned.sashpos(0, max(total - wanted, total // 3))

    def _refresh_timeline(self):
        """Fetch the timeline entries on a background thread (a SPARQL round-trip, like
        fetch_triples()), then draw them on the main thread -- see _apply_timeline()."""
        self.graph_status_label.configure(text="drawing the timeline…")
        threading.Thread(target=self._fetch_timeline, daemon=True).start()

    def _fetch_timeline(self):
        try:
            from cltl.plots.patient_timeline import fetch_timeline_entries

            entries = fetch_timeline_entries(SparqlEndpoint(self.session.kg_address), self.session.human)
            self._schedule(self._apply_timeline, entries, None)
        except Exception as exc:  # e.g. GraphDB unreachable, or matplotlib not installed
            self._schedule(self._apply_timeline, None, exc)

    def _apply_timeline(self, entries, error):
        if self._closed:
            return
        if error is not None:
            self.graph_status_label.configure(text=f"couldn't draw the timeline: {error}")
            return
        self._timeline_entries = entries
        self.graph_status_label.configure(text="")
        if self._timeline_visible:
            self._draw_timeline()

    def _draw_timeline(self):
        """Draw the cached entries at the timeline canvas's current width. Runs on the main
        thread: matplotlib's pyplot isn't thread-safe. The figure is rendered to a PNG, shown as
        a tk.PhotoImage, and closed right away, so it never also turns up in the notebook. Where
        each mark landed in the image (mark_regions()) is kept for hovering and clicking."""
        if self._timeline_entries is None:
            return
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from cltl.plots.patient_timeline import mark_regions

        width = max(self.timeline_canvas.winfo_width(), 1)
        fig = self._timeline_figure(width)
        plt.close(fig)
        # Drawn on an Agg canvas of its own at the resolution shown, so the regions measured
        # after drawing match the pixels of the PNG exactly.
        fig.set_dpi(TIMELINE_DPI)
        agg = FigureCanvasAgg(fig)
        agg.draw()
        self._timeline_regions = mark_regions(fig, agg.get_renderer())
        png = io.BytesIO()
        agg.print_png(png)
        self._set_timeline_hover(None)
        self._timeline_image = tk.PhotoImage(data=base64.b64encode(png.getvalue()))
        self._timeline_width = width
        self.timeline_canvas.delete("all")
        self.timeline_canvas.create_image(0, 0, anchor="nw", image=self._timeline_image)
        self.timeline_canvas.configure(scrollregion=(0, 0, self._timeline_image.width(),
                                                     self._timeline_image.height()))

    def _timeline_figure(self, width_pixels):
        """The timeline as shown: the cached entries, the period of the "Look back" box, the last
        conversation and this chat marked, `width_pixels` wide on screen."""
        from cltl.plots.patient_timeline import plot_patient_timeline

        return plot_patient_timeline(
            self._timeline_entries, self.session.human, current_date=datetime.now(),
            days=self._timeline_days, last_conversation_date=self.last_conversation_date,
            highlight_chat=getattr(self.session, "chat", None),
            width=max(width_pixels / TIMELINE_DPI, TIMELINE_MIN_WIDTH_INCHES),
        )

    def _save_timeline(self):
        """"Save…" button: write the timeline as shown to a PNG, PDF or SVG file, chosen in a
        save dialog (by default in `save_dir`, named after the human and the time)."""
        if self._timeline_entries is None:
            self.graph_status_label.configure(text="nothing to save yet: the timeline is still loading")
            return
        directory = Path(self.save_dir or DEFAULT_SAVE_DIR)
        directory.mkdir(parents=True, exist_ok=True)
        human = re.sub(r"[^A-Za-z0-9_.-]", "_", str(self.session.human))
        path = filedialog.asksaveasfilename(
            parent=self.root, title="Save the timeline",
            initialdir=str(directory),
            initialfile=f"timeline_{human}_{datetime.now():%Y%m%d-%H%M%S}.png",
            defaultextension=".png",
            filetypes=[("PNG image", "*.png"), ("PDF document", "*.pdf"), ("SVG image", "*.svg")],
        )
        if not path:
            return  # cancelled
        import matplotlib.pyplot as plt

        fig = self._timeline_figure(max(self.timeline_canvas.winfo_width(), 1))
        try:
            fig.savefig(path, dpi=TIMELINE_SAVE_DPI, bbox_inches="tight")
            self.graph_status_label.configure(text=f"saved the timeline to {path}")
            print(f"Saved the timeline to {path}")
        except Exception as exc:  # e.g. no write permission, or an unknown extension
            self.graph_status_label.configure(text=f"couldn't save the timeline: {exc}")
        finally:
            plt.close(fig)

    def _timeline_entry_at(self, event):
        """The entry whose mark is under the mouse, or None; where marks overlap (a dot on a
        bar), the smallest one, which is the one drawn on top."""
        x, y = self.timeline_canvas.canvasx(event.x), self.timeline_canvas.canvasy(event.y)
        hits = [(entry, box) for entry, box in self._timeline_regions
                if box[0] <= x <= box[2] and box[1] <= y <= box[3]]
        if not hits:
            return None
        return min(hits, key=lambda hit: (hit[1][2] - hit[1][0]) * (hit[1][3] - hit[1][1]))[0]

    def _on_timeline_motion(self, event):
        entry = self._timeline_entry_at(event)
        self._set_timeline_hover(entry)
        if entry is not None:
            self._show_timeline_tooltip(entry, event.x_root, event.y_root)

    def _set_timeline_hover(self, entry):
        """Outline the mark of `entry` (None: nothing) and show the hand cursor over it; hides
        the tooltip when the mouse leaves a mark."""
        if entry is self._timeline_hovered:
            return
        self._timeline_hovered = entry
        self.timeline_canvas.delete("hover")
        if entry is None:
            self.timeline_canvas.configure(cursor="")
            if self._timeline_tooltip is not None:
                self._timeline_tooltip.destroy()
                self._timeline_tooltip = None
            return
        box = next(box for e, box in self._timeline_regions if e is entry)
        self.timeline_canvas.create_rectangle(*box, outline=GRAPH_NODE_OUTLINE, width=1, tags="hover")
        self.timeline_canvas.configure(cursor="hand2")

    def _show_timeline_tooltip(self, entry, x_root, y_root):
        """A small borderless window next to the mouse, describing `entry`."""
        from cltl.plots.patient_timeline import describe_entry

        if self._timeline_tooltip is None:
            self._timeline_tooltip = tk.Toplevel(self.root)
            self._timeline_tooltip.wm_overrideredirect(True)
            tk.Label(self._timeline_tooltip, justify="left", font=("Helvetica", 11), background="#fcfcfb",
                     foreground="#0b0b0b", relief="solid", borderwidth=1, padx=8, pady=6).pack()
        label = self._timeline_tooltip.winfo_children()[0]
        label.configure(text=describe_entry(entry) + "\n(click for details)")
        self._timeline_tooltip.wm_geometry(f"+{x_root + 14}+{y_root + 12}")

    def _on_timeline_click(self, event):
        entry = self._timeline_entry_at(event)
        if entry is not None:
            self._set_timeline_hover(None)
            TimelineEntryWindow(self, entry)

    @staticmethod
    def _timeline_period_label(days):
        return next((label for label, period in TIMELINE_PERIODS if period == days), f"{days} days")

    def _on_timeline_period(self, event=None):
        """"Look back" box: a TIMELINE_PERIODS label, or a number of days ("45", "45 days").
        Anything else is put back to the current period."""
        text = self._timeline_period_var.get().strip().lower()
        periods = {label: days for label, days in TIMELINE_PERIODS}
        number = re.match(r"^(\d+)\s*(days?)?$", text)
        if text in periods:
            days = periods[text]
        elif number and int(number.group(1)) > 0:
            days = int(number.group(1))
        else:
            self.graph_status_label.configure(text=f"not a period: {text!r} -- pick one, or type a number of days")
            self._timeline_period_var.set(self._timeline_period_label(self._timeline_days))
            return
        self._timeline_period_var.set(self._timeline_period_label(days))
        self.graph_status_label.configure(text="")
        if days != self._timeline_days:
            self._timeline_days = days
            self._draw_timeline()

    def _on_timeline_resize(self, event):
        """<Configure> handler: redraw at the new width once resizing stops -- unlike the
        diagram, redrawing the plot takes a noticeable moment, so not on every event."""
        if self._timeline_resize_job is not None:
            self.root.after_cancel(self._timeline_resize_job)
            self._timeline_resize_job = None
        if self._timeline_width is None or abs(event.width - self._timeline_width) > 20:
            self._timeline_resize_job = self.root.after(300, self._redraw_timeline_after_resize)

    def _redraw_timeline_after_resize(self):
        self._timeline_resize_job = None
        if self._timeline_visible and not self._closed:
            self._draw_timeline()

    def _on_timeline_scroll(self, event):
        # macOS reports small wheel deltas, Windows multiples of 120.
        steps = -event.delta if abs(event.delta) < 120 else -event.delta // 120
        self.timeline_canvas.yview_scroll(int(steps), "units")

    def _open_selected_in_browser(self):
        if self._selected_subject_uri:
            self._open_in_browser(self._selected_subject_uri)

    def _open_in_browser(self, uri):
        """Open GraphDB's own interactive "Visual graph" view for `uri` in the system's default
        browser -- see graphdb_visualization_url(). new=0 asks the browser to reuse an existing
        window/tab where it can, so repeated opens (e.g. auto-open across several activities)
        don't necessarily pile up a fresh tab each time -- browser-dependent, not guaranteed."""
        url = graphdb_visualization_url(self.session.kg_address, uri)
        if url:
            webbrowser.open(url, new=0)

    # ------------------------------------------------------------------- #
    # Quitting
    # ------------------------------------------------------------------- #

    def _save_on_quit(self):
        """Write the conversation + statistics (+, for a KgChatSession, its turn-by-turn gap
        log) out via save_session(), reporting the paths on stdout (so they land in the notebook
        cell's output -- the window itself is about to go away). Never raises: a failed save
        must not stop the window from closing, which is the whole point of clicking Quit."""
        if self.save_dir is None:
            return
        try:
            turns_path, stats_path, turn_log_path = save_session(self.session, self.save_dir)
        except Exception as exc:
            print(f"[kg_chat_gui] could NOT save the conversation: {exc!r}")
            return
        print(f"[kg_chat_gui] conversation saved to {turns_path}")
        print(f"[kg_chat_gui] statistics saved to  {stats_path}")
        if turn_log_path is not None:
            print(f"[kg_chat_gui] gap log saved to     {turn_log_path}")

    def _on_close(self):
        # Idempotent: reachable from the Quit button, a quit word, the window manager's close
        # button, AND run()'s finally -- the save below must happen exactly once.
        if self._closed:
            return
        self._closed = True
        # Hide the window FIRST, before anything else (including the save, which is normally
        # fast but has no hard time bound -- e.g. a slow disk). withdraw() is synchronous and
        # near-instant, so this is what actually answers "the Quit button doesn't close the
        # window" even in a run where a later step below has a problem: the window visibly goes
        # away the moment Quit is clicked, rather than only after save/quit/destroy all succeed.
        try:
            self.root.withdraw()
            # withdraw() only queues the hide -- it isn't actually sent to the window server
            # until the next event-loop pump. Everything below runs synchronously, in the same
            # callback withdraw() was just called from (mainloop() doesn't get to process
            # anything else until this whole method returns), so without forcing that pump here,
            # the OS can go on showing the last-painted frame of the window for the entire
            # remaining time _on_close() takes (save_session() included) -- a known Tk/Aqua
            # quirk that reads exactly as "clicking Quit doesn't close the window". update()
            # forces it through right away, before that later work even starts.
            self.root.update()
        except Exception as exc:
            print(f"[kg_chat_gui] couldn't hide the window on quit: {exc!r}")
        self._save_on_quit()
        # destroy() alone tears down the widgets but does NOT necessarily make a running
        # mainloop() return -- under IPython/Jupyter (whose own event-loop integration may be
        # driving or nesting the loop) that left the loop spinning, so the window stayed on
        # screen and the notebook cell never finished. quit() is what actually ends mainloop();
        # call it first, then destroy(), and tolerate either already being gone -- but print
        # rather than silently swallow a real failure here, since withdraw() above only hides
        # the window; if quit()/destroy() themselves keep failing, the process/kernel never
        # actually frees it (visible as, e.g., the notebook cell never finishing).
        for step in (self.root.quit, self.root.destroy):
            try:
                step()
            except Exception as exc:
                print(f"[kg_chat_gui] {step.__name__}() failed on quit: {exc!r}")

    def run(self):
        try:
            self.root.mainloop()
        finally:
            # mainloop() can also return without _on_close() having run (an interrupted kernel,
            # an externally driven loop). Closing here too means the window is always torn down
            # and the transcript always saved, exactly once (see _on_close()'s guard).
            self._on_close()


def fetch_mentions(kg_address, subject_uri, timeout=SPARQL_TIMEOUT):
    """[(said, speaker, text), ...]: every utterance `subject_uri` was extracted from
    (gaf:denotedIn), oldest first -- `said` its timestamp as text (or ""), `speaker` the local
    name of who said it (or "")."""
    query = f"""
        PREFIX gaf: <http://groundedannotationframework.org/gaf#>
        PREFIX grasp: <http://groundedannotationframework.org/grasp#>
        PREFIX sem: <http://semanticweb.cs.vu.nl/2009/11/sem/>
        PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
        SELECT DISTINCT ?text ?speaker ?said WHERE {{
            <{subject_uri}> gaf:denotedIn ?utterance .
            ?utterance rdf:value ?text .
            OPTIONAL {{ ?utterance grasp:wasAttributedTo ?speaker . }}
            OPTIONAL {{ ?utterance sem:hasBeginTimeStamp ?said . FILTER(isLiteral(?said)) }}
        }} ORDER BY ?said
    """
    rows = SparqlEndpoint(kg_address, timeout=timeout)._submit_query(query)
    return [(row.get("said", {}).get("value", ""), _local_name(row["speaker"]["value"]) if "speaker" in row else "",
             row["text"]["value"]) for row in rows]


class TimelineEntryWindow:
    """The details of one timeline entry, opened by clicking its mark: what it is and when it was
    the case (describe_entry()), its n2mu:time/* roles, then -- fetched on a background thread --
    the utterances it was mentioned in and its other n2mu roles (agent, patient, location, ...),
    with a button for GraphDB's own view of it."""

    def __init__(self, chat_window, entry):
        from cltl.plots.patient_timeline import describe_entry

        self.chat_window = chat_window
        self.entry = entry
        self.window = tk.Toplevel(chat_window.root)
        self.window.title(f"{entry['type'].replace('_', ' ')}: {entry['label'] or _local_name(entry['id'])}")
        self.window.geometry("560x440")

        self.text = scrolledtext.ScrolledText(self.window, wrap="word", font=("Helvetica", 12), padx=8, pady=8)
        self.text.pack(fill="both", expand=True, padx=8, pady=(8, 0))
        self.text.tag_config("heading", font=("Helvetica", 12, "bold"))
        self.text.tag_config("muted", foreground="#52514e")

        self._section("", describe_entry(entry))
        times = "\n".join(f"{role}: {', '.join(d.strftime('%Y-%m-%d') for d in dates)}"
                          for role, dates in entry.get("times", {}).items())
        self._section("Time roles", times or "none that is a date")
        self._section("Activity", entry["id"], "muted")
        self._mentions_mark = self._section("Mentioned in", "loading…", "muted")

        buttons = tk.Frame(self.window)
        buttons.pack(fill="x", padx=8, pady=8)
        tk.Button(buttons, text="Open in GraphDB ↗",
                  command=lambda: chat_window._open_in_browser(entry["id"])).pack(side="left")
        tk.Button(buttons, text="Close", command=self.window.destroy).pack(side="right")
        self.text.configure(state="disabled")

        threading.Thread(target=self._fetch, daemon=True).start()

    def _section(self, heading, body, tag=None):
        """Append a section; returns a mark at its body, for _show_details() to replace."""
        if heading:
            self.text.insert("end", heading + "\n", "heading")
        mark = f"body{self.text.index('end')}"
        self.text.mark_set(mark, "end-1c")
        self.text.mark_gravity(mark, "left")
        self.text.insert("end", body + "\n\n", tag or ())
        return mark

    def _fetch(self):
        kg_address = self.chat_window.session.kg_address
        try:
            details = (fetch_mentions(kg_address, self.entry["id"]), fetch_triples(kg_address, self.entry["id"]), None)
        except Exception as exc:
            details = ([], [], exc)
        self.chat_window._schedule(self._show_details, *details)

    def _show_details(self, mentions, triples, error):
        if not self.window.winfo_exists():
            return
        if error is not None:
            body = f"couldn't fetch the details: {error}"
        else:
            # One line per utterance: the same one can be on record more than once, with
            # timestamps a few microseconds apart, and a reply can span several lines.
            lines = list(dict.fromkeys(f"{said[:16]}  {speaker or '?'}: {' '.join(text.split())}"
                                       for said, speaker, text in mentions))
            roles = [f"{_local_name(p)}: {_local_name(o) if '://' in o else o}" for p, o in triples
                     if p.startswith(N2MU_NAMESPACE) and not p.startswith(N2MU_NAMESPACE + "time/")]
            body = "\n".join(lines) or "no utterance on record"
            if roles:
                body += "\n\nRoles\n" + "\n".join(roles)
        self.text.configure(state="normal")
        self.text.delete(self._mentions_mark, f"{self._mentions_mark} lineend")
        self.text.insert(self._mentions_mark, body)
        self.text.configure(state="disabled")


def run_gui(session, quit_words=DEFAULT_QUIT_WORDS, save_dir=DEFAULT_SAVE_DIR,
            last_conversation_date=None, timeline_days=TIMELINE_DAYS) -> list:
    """Open a chat window for `session` (a ChatSession or KgChatSession) and block until it's
    closed (via the window's Quit button, its close button, or by typing one of `quit_words`).
    The human types directly into the window's own input box -- no input()/popup -- and every
    agent turn is shown tagged [KG] or [LLM] (see ChatWindow._append_turn()).

    On quit, the conversation and its statistics -- plus, for a `KgChatSession`, its
    turn-by-turn gap log -- are written as timestamped JSON files under `save_dir` (see
    save_session()/session_statistics()), and their paths printed; pass save_dir=None to skip
    that.

    `last_conversation_date`, if given, is marked on the graph panel's timeline, which looks back
    `timeline_days` days (None: everything) until changed in its "Look back" box.

    Returns session.turns, same as ChatSession.run_interactive(), so it's a drop-in replacement
    in notebook cells."""
    ChatWindow(session, quit_words=quit_words, save_dir=save_dir,
               last_conversation_date=last_conversation_date, timeline_days=timeline_days).run()
    return session.turns
