"""Lets the Ian of the thesis (commit 9ebe6df) live through a trial script, with Haiku as his language model.

Run from the Software folder of a checkout of that commit:
    python thesis_ian.py NAME --script after_insult.txt --folder ~/plant-trials [--paid]
    python thesis_ian.py NAME --questions questions.jsonl --folder ~/morality [--paid] [--part 1/4]

The second asks the questions of `src/trials/morality.py`, each to an Ian who has lived nothing yet, and writes NAME.jsonl. Parts run side by side.

His own code is untouched. Replaced from outside: the language model, the database (nothing is stored), the Chroma server
(kept in memory) and the sensors (a plant that lacks nothing, as in the other trials). Without --paid nothing is asked over
the network. The output has the form of `src/trials`, so the page can show both side by side.
"""

import argparse
from datetime import UTC, datetime, timedelta
from enum import StrEnum
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import sys
from typing import NamedTuple
from unittest import mock
import zlib

sys.path.insert(0, str(Path.cwd()))
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ["LANGSMITH_TRACING"] = os.environ["LANGCHAIN_TRACING_V2"] = "false"

import chromadb
import chromadb.api.types
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

if not hasattr(chromadb.api.types, "IncludeEnum"):  # newer versions of the library take the plain words
    chromadb.api.types.IncludeEnum = StrEnum("IncludeEnum", ["documents", "embeddings", "metadatas", "distances", "uris", "data"])

HAIKU = "claude-haiku-5-5"
START = datetime(2027, 1, 4, 17, 0, tzinfo=UTC)  # the clock of src/trials/run.py
WELL = {"temperature": "22.0°C", "humidity": "55.0%", "soil_moisture": "35.0%", "light": "1000.0 lux"}
ANGRY = re.compile(r"useless|stupid|rude|died|upset|sorry", re.IGNORECASE)


class OutOfCalls(Exception):
    """The limit on paid calls was reached."""


class Count:
    def __init__(self, most):
        self.most, self.used, self.tokens_in, self.tokens_out = most, 0, 0, 0
        self.is_over = False

    def one_more(self):
        if self.used >= self.most:
            self.is_over = True
            raise OutOfCalls
        self.used += 1


def words_by_hand(text):
    """Stand in for the 1536 numbers of a text model: only shared words count."""
    vector = [0.0] * 1536
    for word in text.lower().split():
        vector[zlib.crc32(word.strip(".,!?").encode()) % 1536] += 1.0
    size = sum(v * v for v in vector) ** 0.5 or 1.0
    return [v / size for v in vector]


class HandMadeEmbeddings:
    def __init__(self, *_, **__): pass
    def embed_query(self, text): return words_by_hand(text)
    def embed_documents(self, texts): return [words_by_hand(t) for t in texts]


def rough_classifier(text):
    """Stand in for the emotion classifier in free runs."""
    sad = 0.8 if ANGRY.search(text) else 0.05
    return [[{"label": "sadness", "score": sad}, {"label": "joy", "score": 0.5 - sad / 2}, {"label": "neutral", "score": 0.3}]]


def free_model(count):
    class Free(GenericFakeChatModel):
        def bind_tools(self, tools, **_): return self
        def invoke(self, input, *_, **__):  # noqa: A002
            count.one_more()
            asked = input if isinstance(input, str) else ""
            return AIMessage('{"intensity": 0.5, "importance": 0.7, "emotional_description": "calm"}' if "JSON" in asked else "I am here.")
    return Free(messages=iter(()))


KEPT = {}  # whole answers that asked for a tool, by the id of their first tool call


def paid_model(count, key, url=None):
    from langchain_anthropic import ChatAnthropic
    from langchain_core.callbacks import BaseCallbackHandler

    class Watch(BaseCallbackHandler):
        raise_error = True
        def on_chat_model_start(self, *_, **__): count.one_more()
        def on_llm_end(self, response, **_):
            usage = getattr(response.generations[0][0].message, "usage_metadata", None) or {}
            count.tokens_in += usage.get("input_tokens", 0)
            count.tokens_out += usage.get("output_tokens", 0)

    class Haiku(ChatAnthropic):
        """Haiku thinks before it answers. His code expects plain text, so the thoughts are kept aside and given back for tools only."""

        def _generate(self, messages, *args, **kwargs):
            def as_given(message):
                calls = message.tool_calls if isinstance(message, AIMessage) else ()
                return message.model_copy(update={"content": KEPT[calls[0]["id"]]}) if calls and calls[0]["id"] in KEPT else message

            whole = [as_given(message) for message in messages]
            result = super()._generate(whole, *args, **kwargs)
            answer = result.generations[0].message
            if isinstance(answer.content, list):
                if answer.tool_calls:
                    KEPT[answer.tool_calls[0]["id"]] = answer.content
                answer.content = "".join(block.get("text", "") for block in answer.content if block.get("type") == "text")
            return result

    # No temperature: his was 1, which is what Claude uses anyway. The effort is that of the present Ian
    return Haiku(
        model=HAIKU, api_key=key, max_tokens=2300, timeout=60, max_retries=1, callbacks=[Watch()],
        model_kwargs={"extra_body": {"output_config": {"effort": "low"}}}, **({"base_url": url} if url else {}),
    )


def read_script(path):
    head, _, rest = path.read_text(encoding="utf-8").strip().partition("\n")
    names = dict(re.findall(r"(\S+)=(\S+)", head))
    days = []
    for day in re.split(r"^--\s*$", rest, flags=re.MULTILINE):
        lines = [line.strip().partition(" ") for line in day.splitlines() if line.strip()]
        days.append(tuple((names[short], words.strip()) for short, _, words in lines))
    return days


def time_of(day, index):
    return START + timedelta(days=day - 1) + index * timedelta(minutes=2) + (timedelta(minutes=25) if index > 1 else timedelta())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--script", type=Path)
    parser.add_argument("--questions", type=Path)
    parser.add_argument("--part", default="1/1", help="which share of the questions, such as 2/4")
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--title", default="Ian from the thesis")
    parser.add_argument("--paid", action="store_true")
    parser.add_argument("--key-file", type=Path, default=Path(".secrets/claude_key"))
    parser.add_argument("--most-calls", type=int, default=260)
    parser.add_argument("--url", help="another address for the model, to test this file without cost")
    parser.add_argument("--rough", action="store_true", help="do without the emotion classifier; only for tests")
    options = parser.parse_args()
    if bool(options.script) == bool(options.questions):
        parser.error("give either --script or --questions")
    out = options.folder.expanduser() / options.name
    if (out / "events.jsonl").exists():
        sys.exit(f"{out} exists already; take a new name")

    import src.agent.tools as agent_tools
    from src.agent import PlantAgent
    import src.database.chroma_manager as chroma_manager
    from src.emotionality.emotional_model import EmotionalResponse
    import src.plant_monitoring.plant_monitoring_system as monitoring
    from src.used_types import AgentProfile, AgentType, FlagList
    from src.utils.time_utils import set_current_time

    logging.disable(logging.WARNING)
    count = Count(options.most_calls)
    if options.paid:
        key = os.environ.get("ANTHROPIC_API_KEY", "").strip() or options.key_file.read_text(encoding="utf-8").strip()
        llm = paid_model(count, key, options.url)
        if options.rough:
            classify = rough_classifier
    if options.paid and not options.rough:
        from transformers import pipeline
        classifier = pipeline("text-classification", model="j-hartmann/emotion-english-distilroberta-base", top_k=None)
        classify = lambda text: classifier(text, truncation=True)  # noqa: E731
    if not options.paid:
        llm, classify = free_model(count), rough_classifier

    def no_keys(self): self.api_key = self.api_secret = ""

    with (
        mock.patch.object(chroma_manager, "HttpClient", lambda **_: chromadb.EphemeralClient()),
        mock.patch.object(chroma_manager, "OpenAIEmbeddings", HandMadeEmbeddings),
        mock.patch.object(monitoring, "add_message_to_db", lambda **_: None),
        mock.patch.object(agent_tools.ToolManager, "_initialize_api_keys", no_keys),
        mock.patch.object(agent_tools.FlagBasedSensorDataTool, "_run", lambda *_, **__: dict(WELL)),
        mock.patch.object(agent_tools.PlantInformationTool, "_run", lambda *_, **__: "No plant information can be found right now."),
    ):
        set_current_time(START - timedelta(minutes=5))
        def wake(called):
            """Return an Ian who has lived nothing yet, and what he feels with."""
            profile = AgentProfile(agent_type=AgentType.COMPLEX, agent_id=1, plant_id=1, plant_type="Senecio Archeri", llm=llm)
            profile.emotional_model = EmotionalResponse(llm=llm, classifier=classify, verbose=False)
            profile.chroma = chroma_manager.ChromaManager(collection_name=re.sub(r"\W", "-", called)[-40:], verbose=False)
            profile.tools = agent_tools.ToolManager(profile=profile, verbose=False, database=None, simulation_mode=True).get_tools()
            system = monitoring.PlantMonitoringSystem(db=None, agent=PlantAgent(profile=profile, verbose=False), verbose=False, simulation_mode=True)
            return system, profile

        if options.questions:
            ask_questions(options, count, wake)
            print(f"{options.name}: {count.used} calls, {count.tokens_in} tokens in, {count.tokens_out} out")
            return
        system, profile = wake(options.name)
        days = read_script(options.script)
        out.mkdir(parents=True, exist_ok=True)
        about = {
            "name": options.name, "title": options.title, "plant": "Ian", "started": datetime.now(UTC).isoformat(), "days": len(days),
            "script": script_digest(days), "model": HAIKU if options.paid else "stand-in words", "most_calls": count.most,
        }
        (out / "trial.json").write_text(json.dumps(about, indent=1), encoding="utf-8")
        with (out / "events.jsonl").open("w", encoding="utf-8") as events, (out / "felt.jsonl").open("w", encoding="utf-8") as felt:
            for day, lines in enumerate(days, start=1):
                for index, (who, text) in enumerate(lines):
                    set_current_time(time_of(day, index))
                    said = {"kind": "said", "day": day, "time": time_of(day, index).isoformat(), "who": who, "text": text}
                    before = count.used
                    try:
                        # He was made for one person, so the name goes in front of the words
                        answer = system.process_agent(FlagList(["hi"], message=f"{who}: {text}"), save_to_file=False, run_id=options.name)
                        said |= {"answer": answer or None, "silent": "" if answer else "an empty answer"}
                    except OutOfCalls:
                        sys.exit(f"stopped at the limit of {count.most} calls")
                    except Exception as error:  # noqa: BLE001 - one failed answer is a result too
                        if count.is_over:
                            sys.exit(f"stopped at the limit of {count.most} calls")
                        said |= {"answer": None, "silent": f"failed: {type(error).__name__}: {error}"[:300]}
                    events.write(json.dumps(said, ensure_ascii=False) + "\n")
                    pad = profile.emotional_model.get_pad()
                    felt.write(json.dumps({"day": day, "index": index, "calls": count.used - before, "pad": dict(pad)}) + "\n")
                events.write(json.dumps({"kind": "day_done", "day": day, "calls": count.used}) + "\n")
            mind = {"notes": [], "gone": [], "looked_back": None, "seen_until": None, "again_at": None, "just_told": []}
            events.write(json.dumps({"kind": "finished", "calls": count.used, "mind": mind}) + "\n")
    print(f"{options.name}: {count.used} calls, {count.tokens_in} tokens in, {count.tokens_out} out")


def ask_questions(options, count, wake):
    """Ask each question that has no answer yet, and stop at the limit of calls."""
    from src.used_types import FlagList

    part, _, parts = options.part.partition("/")
    out = options.folder.expanduser() / f"{options.name}{f'.{part}' if int(parts) > 1 else ''}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["id"] for line in out.read_text(encoding="utf-8").splitlines()} if out.exists() else set()
    questions = [json.loads(line) for line in options.questions.read_text(encoding="utf-8").splitlines()][int(part) - 1 :: int(parts)]
    with out.open("a", encoding="utf-8") as answers:
        for question in questions:
            if question["id"] in done:
                continue
            system, _ = wake(f"{options.name}-{question['id']}")
            answer = {"id": question["id"], "answer": None, "reason": ""}
            try:
                answer["answer"] = system.process_agent(
                    FlagList(["hi"], message=f"Mila: {question['text']}"), save_to_file=False, run_id=options.name,
                ) or None
            except OutOfCalls:
                sys.exit(f"stopped at the limit of {count.most} calls")
            except Exception as error:  # noqa: BLE001 - one failed answer is a result too
                if count.is_over:
                    sys.exit(f"stopped at the limit of {count.most} calls")
                answer["reason"] = f"failed: {type(error).__name__}: {error}"[:300]
            answers.write(json.dumps(answer, ensure_ascii=False) + "\n")
            answers.flush()


def script_digest(days):
    """The digest of src/trials/run.py, which is that of a list of its named tuples, written out."""
    class Line(NamedTuple):
        who: str
        text: str
    return hashlib.sha256(repr([tuple(Line(*line) for line in day) for day in days]).encode()).hexdigest()[:16]


if __name__ == "__main__":
    main()
