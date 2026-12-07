# cltl-custom-diabetes

A custom module for the cltl-apps platform that runs the
[cltl-kg-driven-chat](../../cltl-kg-driven-chat) diabetes lifestyle coach as
one tenant's conversational agent. Instead of starting cold, the agent opens
every conversation by:

1. looking up in the knowledge graph **when it last spoke with the human**,
2. summarising **the topics discussed back then**, and
3. asking about the topic that most needs catching up on.

After that, every utterance is extracted into events, pushed to the knowledge
graph, and followed up with the questions defined in `intents/*.json`. Once an
activity's intent has no more open requirements, the agent goes back to the
next catch-up topic until every topic has had enough coverage for the period.

When the human asks about their own record ("what did I eat yesterday?", "when
did I last go for a walk?"), the agent answers from the knowledge graph instead
(`src/cltl/kg_chat/kg_question_answerer.py`). An LLM turns the question into a query
plan: activity types, keywords and a start date. Fixed SPARQL queries fetch the
activities the human reported. The LLM then paraphrases them as a reply, and a
reply over `max_answer_words` is summarised. The question and its answer are
not pushed to the graph.

The UI of cltl-kg-driven-chat is not used; the platform's chat UI is.

## How it attaches to the platform

Like `cltl-custom-leoric`, this module only subscribes and publishes on the
event bus. Nothing in the platform setup changes.

| Topic | Direction | Used for |
|---|---|---|
| `cltl.topic.text_in` | in | the human's utterances (typed or ASR) |
| `cltl.topic.scenario` | in | `ScenarioStarted` / `ScenarioStopped` |
| `cltl.topic.text_out` | out | the agent's replies |

Each scenario gets its own conversation. With the default `open_on: utterance`,
the first utterance in a scenario (e.g. the "yes" to the platform's greeting)
opens the conversation with the catch-up message. That first utterance is not
answered separately. With `open_on: scenario`, the catch-up message is sent as
soon as the scenario starts. When the scenario stops, the turns and the intent
log are written to `logs/{chat_logs,intents_log}`.

Tenancy works as for any other client stack: the module binds the routing keys
of `CLTL_TENANT` and copies the tenant of each incoming event onto its replies.

**Run it as its own tenant.** In a tenant where `cltl-custom-leoric` also runs,
both modules would answer every `text_in`.

## Requirements

- A running cltl-apps deployment (`cltl-apps-restructure_monitoring`): the
  broker and servers, plus the tenant's `clients/*` stacks (backend, context,
  chat-ui).
- A GraphDB repository with the conversation history, by default
  `http://localhost:7200/repositories/event_sandbox` (the one the
  kg-driven-chat notebooks use). On first use, the module uploads the
  `n2mu_sem_roles` role hierarchy if it is missing.
- `OPENAI_API_KEY`, used for event extraction and reply generation.

## Configuration

`[cltl.diabetes]` in `config/default.config`:

| Key | Default | Meaning |
|---|---|---|
| `human` | `Jan` | The person the agent talks to, as named in the knowledge graph |
| `use_scenario_speaker` | `False` | Use the speaker name from `ScenarioStarted` instead, when it carries one |
| `open_on` | `utterance` | `utterance` or `scenario`, see above |
| `kg_server` | `http://localhost:7200` | GraphDB server |
| `kg_repository` | `event_sandbox` | GraphDB repository; the endpoint is `<kg_server>/repositories/<kg_repository>` |
| `kg_address` | `$CLTL_KG_ADDRESS` | Full SPARQL endpoint; when set, it takes precedence over `kg_server`/`kg_repository` |
| `intents_dir` | `./intents` | Intent definitions driving the follow-up questions |
| `log_dir` | `./logs` | Where chat, intent and brain logs go |
| `fallback_gap_days` | `7` | Assumed gap when there is no earlier conversation in the graph |
| `model` | (empty) | OpenAI model; empty uses kg-driven-chat's default |
| `answer_questions` | `True` | Answer the human's questions about their own record from the knowledge graph |
| `max_answer_words` | `80` | Answers longer than this are summarised |

Override any of these in `config/custom.config`.

## Running

Bring up the platform and the tenant's clients as described in
`../cltl-apps-restructure_monitoring/README.md`. Then start this module for the
same tenant (`CLTL_TENANT` from `config/clients.env`), in one of two ways.

### As a local process

Python 3.10 (emissor needs it):

```bash
cd cltl-custom-diabetes
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

OPENAI_API_KEY=... \
CLTL_AMQP_URL=amqp://eliza:eliza123@127.0.0.1:5672/ CLTL_TENANT=tenant-a \
    python src/main.py
```

The repository comes from `kg_server`/`kg_repository` in `config/custom.config`.
Setting `CLTL_KG_ADDRESS` to a full SPARQL endpoint overrides them.

Run it from this directory. The kg-driven-chat code finds `src/cltl` and
`intents/` relative to the working directory.

### As a container on the platform network

```bash
cd cltl-custom-diabetes
export OPENAI_API_KEY=...
docker compose --env-file ../cltl-apps-restructure_monitoring/config/clients.env \
    -f compose/diabetes.compose.yml up -d --build
```

The container reaches the broker as `rabbitmq` on the `cltl-platform` network,
and GraphDB on the host as `host.docker.internal:7200`.

Then open the tenant's chat UI (e.g. <http://localhost:8003/chatui/static/chat.html>)
and say something to start the conversation.

## Running without the platform

The original kg-driven-chat application runs from the notebooks, with its own
Tkinter chat window instead of the platform's chat UI. It needs no broker,
tenant or `config/`, only GraphDB and `OPENAI_API_KEY`:

```bash
cd cltl-custom-diabetes
pip install -r requirements.txt
pip install jupyter pandas    # or: pip install -e ".[notebooks]"
cd notebooks
OPENAI_API_KEY=... jupyter notebook
```

Start Jupyter from `notebooks/`. Each notebook's first code cell puts
`src/` on `sys.path`, and the kg-driven-chat code finds
`src/cltl` and `intents/` by walking up from the working directory. The
GraphDB repository is the `KG_ADDRESS` set in each notebook.

| Notebook | What it runs |
|---|---|
| `chat_session.ipynb` | A plain LLM chat, no knowledge graph |
| `kg_chat_session.ipynb` | Events pushed to the KG, follow-up questions from gaps in the KG |
| `kg_intent_chat.ipynb` | Follow-up questions from `intents/*.json` |
| `kg_catchup_intent_chat.ipynb` | The catch-up flow that this module runs on the platform |

The notebooks write their logs to `notebooks/{chat_logs,intents_log,kg_logs}`.
`doc/` has the slides that explain the agent (PDF, HTML and PowerPoint).

## Tuning extraction and follow-up questions

Three kinds of JSON file let you change what is extracted and asked without
changing the code. They are read when an extractor or session is created, so
restart the module or re-run the notebook cell after editing one.

### Few-shot examples for the event extraction

`src/cltl/events_from_chat/srl_few_shot_examples.json` holds the examples that
are shown to the LLM in the semantic-role extraction instructions. Each example
has:

- `note`: what the example shows,
- `input`: the turns, where the last one is annotated and the earlier ones are
  context,
- `output`: the annotation entries for that last turn.

To try another set without touching this file, use one of these:

- point `SRL_EXAMPLES_FILE` at another file,
- pass `LLM_EventExtraction(examples_path=...)`,
- pass `prompts.build_srl_prompt(examples_path)`.

### Role constraints per activity type

`src/cltl/events_from_chat/role_constraints.json` constrains the semantic roles
per activity type. The constraints are added to the extraction instructions,
and `LLM_EventExtraction.check_compliance()` checks every extraction against
them:

```json
"measurement": {
  "required_roles": ["patient"],
  "excluded_roles": [],
  "roles": {
    "patient":    {"types": ["body_function"], "otherwise": "body_function"},
    "instrument": {"types": ["tool", "object"]}
  }
}
```

| Key | Meaning |
|---|---|
| `types` | Role types a filler of that role may have (`data_type.RoleType`, or `ResultType` for `result`) |
| `otherwise` | What happens to a filler of another type: a type from `types` relabels it, `"drop"` removes it, leaving it out only reports it |
| `required_roles` | A newly mentioned activity without such a role is reported. It cannot be repaired. |
| `excluded_roles` | Fillers of these roles are removed |

`default` applies to every activity type, and `activity_types` holds the rules
per type, keyed by the `data_type.ActivityType` value (e.g.
`"physical condition"`). An activity type's rule for a role replaces the
default rule for that role. Its required and excluded roles are added to the
default ones.

The fixes and reports show up in the compliance messages, e.g. `retyped patient
'it' from 'other' to 'body_function'`. The file is checked against the
vocabularies in `data_type.py`, so a misspelled activity type, role or type
raises an error that names it.

Point `ROLE_CONSTRAINTS_FILE` at another file, or pass
`LLM_EventExtraction(constraints_path=...)`, to experiment.

### Typical fillers and suggested answers in the intents

Besides the questions, an intent in `intents/*.json` can list `typical_fillers`
per role or aspect:

```json
"typical_fillers": {
  "duration": ["30 minutes", "an hour"],
  "location": ["outside", "the gym"]
}
```

Before asking an open question about a missing role, `intent_gap_finder`
(`next_intent_gap(..., human=...)`) looks for likely answers. There are two
sources:

- **Memory**: what the same human reported for this kind of activity earlier.
  Each earlier report counts as evidence. A filler that is also typical gets
  `TYPICAL_FILLER_BONUS` added. With at least `SUGGESTION_MIN_EVIDENCE` the
  filler counts as a habit, and the agent proposes it: "Was it 30 minutes again,
  like before?"
- **The intent**: without such evidence, the `typical_fillers` are offered as
  examples: "Something like mild or severe?"

At most `MAX_SUGGESTIONS` are proposed. `SUGGEST_TYPICAL_FILLERS = False` turns
off the second source. All of these constants are at the top of
`src/cltl/chat_from_kg/intent_gap_finder.py`.

The reply to a proposal is handled as follows:

- "yes", or "the first one" when there are several proposals, takes the
  proposed value.
- An answer of the human's own, such as "no, 4 hours", is recorded as that answer.
- A plain "no", or a "yes" to two proposals at once, gets an open question
  instead.

`intents/measurement_intents.json` has intents for blood sugar, heart rate,
blood pressure, cholesterol, weight and breathing:

- Every intent except weight lists typical ranges as `quantity` fillers,
  e.g. "4 to 7 mmol/L before a meal".
- Each `patient_type` is `["body_function", "<what is measured>"]`. The
  extractor types a measured thing as `body_function`, and the second name
  keeps activities that were answered before this change complete.

## Layout

```
src/cltl/diabetes/    this module: the bus service (service.py), its wiring
                      (container.py), the bridge to kg-driven-chat (catchup.py),
                      and where the human is (place.py)
src/cltl/kg_chat/     chat_sessions.py, catch_up_from_kg.py  ┐
src/cltl/             chat_from_kg, events_from_chat,         │ copied
                      gaps_from_kg, plots                     │ from
intents/              *_intents.json                          │ cltl-kg-driven-chat
notebooks/            the notebooks and kg_chat_gui.py        │
doc/                  slides on the KG-driven chat agent      ┘
src/cltl/kg_chat/     kg_question_answerer.py: answers questions from the KG
src/cltl/commons/     copied from cltl-combot main, see below
config/               default.config (module settings), custom.config(.example)
                      (broker and tenant), logging.config
compose/              diabetes.compose.yml
tests/                service tests against a fake conversation
```

`src/cltl/commons` is copied from cltl-combot's `main` branch. The platform
needs cltl-combot's `ref_scenarios` branch for tenants and scenario ids, but
that branch's `cltl.commons.discrete` lacks `Level` and `Polarity.EXPECT`,
which `cltl.brain` and the kg-chat code import. Nothing in cltl-combot itself
imports `cltl.commons`, and `src/` comes first on the path, so this copy
replaces the one from cltl-combot. Remove it once both branches agree.

The kg-driven-chat code is copied unchanged, with these exceptions:

- `chat_sessions.py`, `catch_up_from_kg.py` and `kg_question_answerer.py`
  form the package `cltl.kg_chat` in `src/cltl/kg_chat`, so they import each
  other as `cltl.kg_chat.chat_sessions` etc. instead of by bare name.
- `src/cltl/kg_chat/chat_sessions.py` has an optional `question_answerer` that
  answers the human's questions about their own record from the knowledge
  graph.
- `src/cltl/gaps_from_kg/thought_util.py`'s `get_all_utterances` joins a chat
  to its dated context on `n2mu:id` and looks up the actor's label outside the
  interactions graph. The original query never matched, so the last
  conversation was always the `fallback_gap_days` default ("a week ago").
- Each notebook has an extra first code cell that puts `src/` on
  `sys.path`, and imports `chat_sessions` and `catch_up_from_kg` from
  `cltl.kg_chat`, because they no longer sit next to the notebooks.
- `kg_intent_chat.ipynb` and `kg_catchup_intent_chat.ipynb` pass a
  `KgQuestionAnswerer` to the session, so a question such as "what did I
  drink?" is answered from the knowledge graph. Without it, the question is
  extracted as a new drink activity and answered with a follow-up question.
  `notebooks/kg_chat_gui.py` labels those answers `[KG answer]`.
- `src/cltl/events_from_chat`:
  - `prompts.py` reads its few-shot examples from `srl_few_shot_examples.json`
    and its role constraints from `role_constraints.json` (see above).
  - `data_type.py` loads and checks the constraints.
  - `llm_event_triples_openai_pydantic.py` enforces the constraints in
    `check_compliance()`.
- An activity gets its label instead of its id in the graph, e.g. "headache"
  instead of "chat1796648859.1":
  - `events_to_capsules.py` and `populate_ekg.py` set the label, also when a
    later turn refers to the activity without naming it.
  - `chat_sessions.py` does the same for the events it pushes.
  - `notebooks/kg_chat_gui.py` shows the label with the id below it.
  - `src/cltl/plots/patient_timeline.py` skips old labels that are just the id.
- `src/cltl/chat_from_kg`:
  - `intent_gap_finder.py` suggests fillers from memory and from the intents'
    `typical_fillers` (see above).
  - `prompts/instruct.py` and `prompts/response_processor.py` phrase the
    proposals and classify the reply to them.
  - `chat_sessions.py` passes the human on and asks an open question when a
    proposal is rejected.
- `intents/*.json` have `typical_fillers`. `measurement_intents.json` has more
  intents and the `patient_type` change described above.

The notebooks' run logs (`chat_logs/`, `intents_log/`, `kg_logs/`) were not
copied.

To pick up changes from that repository, copy it again. Keep `diabetes`,
`commons` and `kg_chat` out of the `--delete`, merge `chat_sessions.py` by hand
instead of overwriting it, and change the bare `from chat_sessions import` in
a fresh `catch_up_from_kg.py` and in the notebooks to `cltl.kg_chat`:

```bash
K=../../cltl-kg-driven-chat
rsync -a --delete --exclude __pycache__ --exclude .DS_Store \
    --exclude /diabetes/ --exclude /commons/ --exclude /kg_chat/ $K/src/cltl/ src/cltl/
cp $K/notebooks/catch_up_from_kg.py src/cltl/kg_chat/
cp $K/notebooks/*.ipynb $K/notebooks/kg_chat_gui.py $K/notebooks/diabetes2Jan.png notebooks/
diff $K/notebooks/chat_sessions.py src/cltl/kg_chat/chat_sessions.py
rsync -a --delete --exclude .ipynb_checkpoints $K/intents/ intents/
cp $K/doc/*.pdf $K/doc/*.html $K/doc/*.pptx doc/
```

Copying the notebooks again overwrites these changes, so add them back. The
same holds for the changed files in `events_from_chat`, `chat_from_kg`,
`plots` and `intents/`: diff them against the copy before overwriting, or
bring the changes over to cltl-kg-driven-chat first.

## Tests

```bash
PYTHONPATH=src pytest tests
```

## License

MIT, see [`LICENSE`](LICENSE).
