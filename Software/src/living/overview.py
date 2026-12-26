"""What the page tells under "All it can do and has done": its abilities, what it did so far, and the prompts it runs on."""

from datetime import timedelta
import re
from typing import Any, Final

from src.inner_life.opinions import SOMEONE
from src.inner_life.response import PROMPTS

from .service import Service

# What the page calls each thing that it does by itself, once and more often
DID: Final = {
    "look": "looked around", "remember": "tried to remember something", "think_of": "thought about somebody or something",
    "make_up_mind": "made up its mind", "write": "wrote something down", "say": "spoke first", "use": "used something",
    "sleep": "went back to sleep", "react": "gave an emoji", "poll": "asked everybody something", "show": "changed the line under its name",
    "look_back": "looked back and left its notes as they were",
    "change_mind": "wrote or changed a note of its own", "let_go_of": "let go of a note",
}
USED_FOR: Final = {
    "persona.md": "How it talks", "listening.md": "How it understands what people say", "own_time.md": "What it does by itself",
    "impulses.md": "What a feeling makes it want to do", "own_mind.md": "How it makes up its own views",
    "story.md": "How it writes its memories",
}


def overview_now(service: Service) -> dict[str, Any]:
    """Return its abilities, with why one is off, and what it has done since it was born."""
    return {"can": _abilities(service), "done": _deeds(service), "prompts": prompts()}


def prompts() -> list[dict[str, Any]]:
    """Return every prompt as it is sent, with the file that holds it."""
    found = []
    for file, use in USED_FOR.items():
        _, *parts = re.split(r"^## Prompt: (.+)$", (PROMPTS / file).read_text(encoding="utf-8"), flags=re.MULTILINE)
        texts = [{"name": name, "text": text.strip()} for name, text in zip(parts[::2], parts[1::2], strict=True)]
        found.append({"use": use, "file": f"_shared/inner-life/{file}", "parts": texts})
    return found


def _abilities(service: Service) -> list[dict[str, Any]]:
    life, outside, config = service.life, service.outside, service.config
    switches, discord = life.switches, config.discord
    has_voice = outside.model_reason is None
    no_voice = "it has no language model"
    where = "in direct messages and one channel" if discord.channel_id else "in direct messages"
    where = "in one channel" if discord.only_channel else where
    whom = "with everybody there" if discord.everyone else "with its owner"
    things = [thing.name for thing in service.world.things()]
    others = [one.name for one in config.neighbours]

    def one(what: str, *, is_on: bool = True, why_not: str = "") -> dict[str, Any]:
        return {"what": what, "is_on": is_on, "why_not": "" if is_on else why_not}

    return [
        one("Feel its body: soil, light, warmth and air", is_on=switches.body, why_not="switched off"),
        one("Have feelings, from its body and from what happens", is_on=switches.body or switches.reasoning, why_not="switched off"),
        one("Talk on this page", is_on=has_voice, why_not=no_voice),
        one(f"Talk on Discord, {where}, {whom}", is_on=discord.on and has_voice, why_not=no_voice if discord.on else "off in the settings"),
        one("Answer with an emoji, and notice those on its words", is_on=discord.on and discord.only_channel, why_not="only in a channel"),
        one("Follow what people in the channel say to each other, and join in when it has a reason",
            is_on=discord.on and discord.everyone, why_not="only in a channel with everybody"),
        one("Give an emoji, ask everybody something and choose the line under its name, by itself",
            is_on=service.group is not None and outside.mind is not None, why_not="only in a channel on Discord"),
        one("Answer /mood, /water, /aboutme and /forget", is_on=discord.on and discord.only_channel, why_not="only in a channel"),
        one("Look at a photo that you show it", is_on=outside.eyes is not None, why_not=no_voice),
        one("Remember in words how it looked on photos of itself", is_on=outside.eyes is not None and switches.memory, why_not=no_voice),
        one("Play twenty questions, riddles and would you rather", is_on=has_voice and switches.talking and switches.opinions,
            why_not=no_voice if switches.talking else "switched off"),
        one("Remember, and let old memories fade or come back", is_on=switches.memory, why_not="switched off"),
        one("Have an opinion of each person, and forget what they ask it to", is_on=switches.opinions, why_not="switched off"),
        one("Make up its own views, and change them over time", is_on=switches.own_mind and outside.mind is not None,
            why_not=no_voice if switches.own_mind else "switched off"),
        one("Get tired of talking and ask for quiet", is_on=switches.talking, why_not="switched off"),
        one("Guess what its room looks like", is_on=switches.memory, why_not="switched off"),
        one("Change slowly in character, night by night", is_on=switches.character, why_not="switched off"),
        one("Do things by itself, such as thinking, writing and speaking first", is_on=outside.mind is not None, why_not=no_voice),
        one(f"Use {_listed(things)} by itself" if things else "Use things around it by itself",
            is_on=bool(things) and outside.mind is not None, why_not="there is nothing for it to use" if not things else no_voice),
        one(f"Talk with {_listed(others)}" if others else "Talk with other plants", is_on=bool(others), why_not="no other plant is set up"),
    ]


def _deeds(service: Service) -> dict[str, Any]:
    tally, state = service.store.tally(), service.life.state
    people = [one for one in state.opinions if one.kind == "person" and one.name != SOMEONE] if state else []
    lines = [
        (tally.heard, "message heard", "messages heard"),
        (tally.answered, "of them answered in words", "of them answered in words"),
        (len(people), "person known", "people known"),
        (tally.memories, "memory", "memories"),
        (tally.turns, "time awake by itself", "times awake by itself"),
        (service.health()["paid_calls_ever"], "paid call to its language model", "paid calls to its language model"),
    ]
    acts = sorted(((count, DID[act]) for act, count in tally.acts.items() if act in DID and act != "sleep"), reverse=True)
    return {
        "since": tally.since,
        "days": max(0, (service.now() - tally.since) // timedelta(days=1)) + 1 if tally.since else 0,
        "counts": [{"count": count, "what": one if count == 1 else more} for count, one, more in lines],
        "acts": [{"count": count, "what": what} for count, what in acts],
    }


def _listed(names: list[str]) -> str:
    return " and ".join(filter(None, [", ".join(names[:-1]), names[-1]]))
