
import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "cltl" / "events_from_chat"))

from cltl.events_from_chat.populate_ekg import CapsuleEncoder
from cltl.combot.infra.config.local import LocalConfigurationContainer
from cltl.events_from_chat.llm_event_triples_openai_pydantic import LLM_EventExtraction
from cltl.events_from_chat.events_to_capsules import get_capsule_with_event_details_from_turn_with_activity_id

LocalConfigurationContainer.load_configuration(config_file=str(ROOT / "config" / "default.config"),
                                               additional_config_files=[str(ROOT / "config" / "custom.config")])
config = LocalConfigurationContainer().config_manager.get_config("cltl.diabetes")

PERSONAS_FILE = config.get("personas_file")
LLM_BASE_URL = config.get("llm_base_url")
LLM_TOOL_CALLS = config.get_boolean("llm_tool_calls")
LLM_TIMEOUT = config.get_float("llm_timeout")

if __name__ == "__main__":

    personas_path = Path(PERSONAS_FILE)
    output_path = personas_path.with_name(f"{personas_path.stem}_extracted_events.jsonl")

    # Load the personas file which contains the events
    with open(personas_path) as f:
        personas = json.load(f)

    llm_extractor = LLM_EventExtraction(base_url=LLM_BASE_URL, tool_calls=LLM_TOOL_CALLS,
                                        timeout=LLM_TIMEOUT, api_key="no-key",
                                        extra_rules=True, temperature=0)

    chat = 0
    processed = set()
    if output_path.exists():
        with open(output_path) as f:
            for line in f:
                try:
                    line_obj = json.loads(line)
                    processed.add(f"{line_obj['person']}-{line_obj['date']}-{line_obj['utterance']}")
                except (json.JSONDecodeError, KeyError):
                    pass

    for persona in personas:
        human = persona["profile"]["name"]

        for day in persona["events"]:

            for category, utterances in day.items():
                if category == "date":
                    continue

                for utterance in utterances:
                    chat += 1

                    # Skip the already processed
                    if f"{human}-{day['date']}-{utterance}" in processed:
                        continue

                    llm_extractor.reset_conversation()

                    try:
                        # LLM-based annotations
                        annotation = llm_extractor.annotate_new_turn(chat, human, day["date"],
                                                                turn={"turn": 1, "speaker": human,
                                                                      "utterance": utterance})
                    except Exception as e:
                        print(f"LLM_Extractor failed: for {human}, on {day['date']}, "
                              f"for {category}: {utterance}\n{e}")
                        continue

                    if annotation:
                        annotation["Output"] = [anno.model_dump(mode="json") for anno in annotation["Output"]]
                        # Get capsules with event details
                        capsules = get_capsule_with_event_details_from_turn_with_activity_id(annotation)
                    else:
                        capsules = []
                        print(f"No events extracted for {human}, on {day['date']}, "
                              f"for {category}: {utterance}")

                    with open(output_path, "a") as out:
                        out.write(json.dumps({"person": human, "date": day["date"],
                                              "utterance": utterance, "category": category,
                                              "capsules": capsules, "annotation":annotation},
                                             cls=CapsuleEncoder) + '\n')

    print(f"Extraction is completed: output written in {output_path}")