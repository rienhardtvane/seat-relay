"""Checks a generated Seat Relay message against the payload it was written from.

The prompt tells Gemini to use only facts from the payload. A prompt is an
instruction, not a guarantee, so every message passes through this check before
it is sent. A message that fails is dropped and a fixed template is sent instead.

Run:  python check_message.py        (validates every example in examples.json)

The rules, in order:
1. Length: at most 60 words for a nudge or an offer, 80 for a season recap.
2. Grounding: every number in the message must appear in the payload.
   Clock times count in both forms (21:00 and 9pm).
3. Tone: no word that implies a penalty or that the season ticket is at risk.
4. Style: no exclamation marks and no emojis.
5. Greeting: a nudge or an offer must address the person by first name.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

MAX_WORDS = {"nudge": 60, "offer": 60, "recap": 80}

NUMBER_WORDS = {
    "en": {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
           "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
           "once": 1, "twice": 2},
    # "ein", "eine", "einen" are left out: in German they are also the article "a"
    "de": {"null": 0, "zwei": 2, "drei": 3, "vier": 4, "fünf": 5, "sechs": 6,
           "sieben": 7, "acht": 8, "neun": 9, "zehn": 10, "elf": 11, "zwölf": 12},
}
# The release mechanic is always a single tap. It describes the product, not the holder.
FIXED_PHRASES = {"en": ["one tap"], "de": ["ein fingertipp"]}

PENALTY_TERMS = {
    "en": ["penalt", "warning", "sanction", "cancel", "revoke", "lose your", "at risk", "strike", "yellow card"],
    "de": ["strafe", "verwarnung", "abmahnung", "sanktion", "kündig", "entzogen", "entzug", "verlier", "gelbe karte"],
}
EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿️]")


def payload_numbers(payload) -> set[int]:
    """Every number the payload contains, including both forms of a clock time."""
    found: set[int] = set()

    def walk(value):
        if isinstance(value, dict):
            for v in value.values():
                walk(v)
        elif isinstance(value, list):
            for v in value:
                walk(v)
        elif isinstance(value, bool):
            return
        elif isinstance(value, (int, float)):
            found.add(int(value))
        elif isinstance(value, str):
            for hh, mm in re.findall(r"\b(\d{1,2}):(\d{2})\b", value):
                found.update({int(hh), int(mm)})
                if int(hh) > 12:
                    found.add(int(hh) - 12)
            for n in re.findall(r"\d+", value):
                found.add(int(n))

    walk(payload)
    return found


def message_numbers(text: str, language: str) -> set[int]:
    """Every number the message states, as digits or as a number word."""
    lowered = text.lower()
    for phrase in FIXED_PHRASES[language]:
        lowered = lowered.replace(phrase, " ")
    found = {int(n) for n in re.findall(r"\d+", lowered)}
    for token in re.findall(r"[a-zäöüß]+", lowered):
        for word, value in NUMBER_WORDS[language].items():
            if token == word or (language == "de" and token == word + "mal"):
                found.add(value)
    return found


def check(payload: dict, text: str) -> list[str]:
    """Returns the list of rule violations. An empty list means the message may be sent."""
    language, kind = payload["language"], payload["message_type"]
    problems = []
    words = len(text.split())
    if words > MAX_WORDS[kind]:
        problems.append(f"too long: {words} words, limit {MAX_WORDS[kind]}")
    ungrounded = message_numbers(text, language) - payload_numbers(payload)
    if ungrounded:
        problems.append(f"numbers not in the payload: {sorted(ungrounded)}")
    for term in PENALTY_TERMS[language]:
        if term in text.lower():
            problems.append(f"penalty wording: '{term}'")
    if "!" in text:
        problems.append("exclamation mark")
    if EMOJI.search(text):
        problems.append("emoji")
    name = payload.get("holder_first_name") or payload.get("member_first_name")
    if kind in ("nudge", "offer") and name not in text.split(".")[0]:
        problems.append("does not address the person by first name in the opening")
    return problems


def main() -> int:
    examples = json.loads((Path(__file__).parent / "examples.json").read_text(encoding="utf-8"))
    by_id, failures = {}, 0
    for kind in ("nudge", "offer", "recap"):
        for ex in examples[kind]:
            by_id[ex["id"]] = ex
            problems = check(ex["payload"], ex["expected_output"])
            words = len(ex["expected_output"].split())
            print(f"{'PASS' if not problems else 'FAIL'}  {ex['id']:28s} {words:3d} words  {'; '.join(problems)}")
            failures += bool(problems)
    for ex in examples["rejected"]:
        problems = check(by_id[ex["payload_ref"]]["payload"], ex["output"])
        caught = bool(problems)
        print(f"{'PASS' if caught else 'FAIL'}  {ex['id']:28s} rejected as expected: {'; '.join(problems) or 'NOT CAUGHT'}")
        failures += not caught
    print("All examples behave as expected." if not failures else f"{failures} example(s) did not behave as expected.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
