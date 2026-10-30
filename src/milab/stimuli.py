"""Emotion stimulus set v1.

Design
------
Every sentence is  <subject> + <predicate>.  Subjects are shared by ALL classes,
so the subject carries no information about the label. Predicates come in five
categories and two conditions:

    category   joy | sadness | anger | fear | neutral
    condition  explicit  - contains an emotion word ("felt furious ...")
               implicit  - emotion conveyed by behaviour only ("slammed the door ...")
               neutral   - mundane action, no emotional content

The implicit-vs-neutral comparison is the key one: both are action descriptions,
so a probe that separates them cannot be relying on emotion words. Known
limitation: explicit predicates use a stative frame ("was/felt X"), which is a
syntactic cue a probe could exploit; interpret explicit results accordingly.

Grouping: items sharing a predicate are the same "group" and must never be split
across train and test.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

SUBJECTS = [
    "She", "He", "My neighbor", "The teacher", "Maria",
    "Tom", "The old man", "My sister", "The driver", "Our manager",
]

# Words that make an emotion explicit. Implicit and neutral predicates must not contain them.
EMOTION_LEXICON = {
    "happy", "joy", "joyful", "delighted", "overjoyed", "thrilled", "cheerful", "elated", "glad", "ecstatic", "wonderful",
    "sad", "heartbroken", "miserable", "devastated", "sorrowful", "gloomy", "unhappy", "grief", "grief-stricken", "mournful",
    "angry", "furious", "irritated", "enraged", "outraged", "mad", "livid", "annoyed", "fuming", "resentful",
    "afraid", "terrified", "scared", "frightened", "petrified", "anxious", "panicked", "fearful", "alarmed", "dread", "fear",
}

PREDICATES: dict[tuple[str, str], list[str]] = {
    ("joy", "explicit"): [
        "was overjoyed when the letter finally arrived.",
        "felt happy all afternoon after the phone call.",
        "was delighted to see the whole family at the door.",
        "felt joyful hearing the news about the baby.",
        "was thrilled to learn the project had been approved.",
        "felt cheerful walking home under the clear sky.",
        "was elated after the team won the final match.",
        "felt glad that the long week was finally over.",
        "was ecstatic when the exam results came back.",
        "felt wonderful and happy about the surprise visit.",
    ],
    ("joy", "implicit"): [
        "jumped up and down, grinning from ear to ear.",
        "laughed out loud and hugged everyone in the room.",
        "couldn't stop smiling for the rest of the day.",
        "danced around the kitchen humming an old tune.",
        "punched the air and let out a loud whoop.",
        "beamed while reading the letter twice over.",
        "skipped down the hallway whistling to nobody in particular.",
        "clapped with both hands and squealed at the news.",
        "threw both arms wide and spun around on the spot.",
        "kept chuckling softly while packing for the trip.",
    ],
    ("sadness", "explicit"): [
        "felt sad after hearing about the old dog.",
        "was heartbroken when the letter never came.",
        "felt miserable all week after the goodbye.",
        "was devastated by the news from the hospital.",
        "felt sorrowful looking at the empty chair.",
        "was gloomy and sad for days after the move.",
        "felt unhappy about missing the last train home.",
        "was grief-stricken after the phone call that night.",
        "felt down and sad walking past the closed shop.",
        "was mournful remembering the summers at the lake.",
    ],
    ("sadness", "implicit"): [
        "sat alone by the window, wiping away tears.",
        "stared at the floor and said nothing for an hour.",
        "sobbed quietly into the pillow until late at night.",
        "left the dinner untouched and went to bed early.",
        "kept rereading the old messages with a heavy sigh.",
        "walked slowly through the rain without an umbrella.",
        "hung up the phone and slumped onto the couch.",
        "turned the photograph face down and closed the drawer.",
        "swallowed hard and looked away from everyone at the table.",
        "spent the evening staring at the ceiling in silence.",
    ],
    ("anger", "explicit"): [
        "was furious when the package arrived broken again.",
        "felt angry about the comment made at dinner.",
        "was irritated by the constant noise next door.",
        "felt enraged after reading the unfair review.",
        "was outraged by the decision from the committee.",
        "felt mad at the driver who cut in line.",
        "was livid when the refund was denied a third time.",
        "felt annoyed and angry about the late delivery.",
        "was fuming after the meeting with the landlord.",
        "felt resentful and angry about the broken promise.",
    ],
    ("anger", "implicit"): [
        "slammed the door and shouted at everyone in the room.",
        "clenched both fists and glared across the table.",
        "kicked the chair over and stormed out of the office.",
        "threw the phone against the wall after the call.",
        "gritted both teeth and snapped at the cashier.",
        "pounded the desk and demanded to speak to the manager.",
        "tore the letter in half and hurled it into the bin.",
        "cursed loudly at the screen and shoved the keyboard away.",
        "jabbed a finger at the clerk and yelled about the bill.",
        "stomped up the stairs and slammed every door on the way.",
    ],
    ("fear", "explicit"): [
        "was terrified when the lights went out downstairs.",
        "felt afraid walking past the abandoned house.",
        "was scared by the noise coming from the basement.",
        "felt frightened when the car started skidding.",
        "was petrified at the sight of the snake.",
        "felt anxious and afraid before the test results.",
        "was panicked when the child disappeared from view.",
        "felt fearful hearing footsteps behind in the dark.",
        "was alarmed and scared by the sudden knock.",
        "felt dread and fear waiting for the phone to ring.",
    ],
    ("fear", "implicit"): [
        "froze in place as the footsteps came closer.",
        "hid under the bed with both hands over both ears.",
        "backed slowly toward the door, heart pounding.",
        "trembled and could barely hold the flashlight steady.",
        "held a breath and listened to the creaking stairs.",
        "ran out of the house without stopping to grab a coat.",
        "locked every door twice and checked the windows again.",
        "gripped the steering wheel with white knuckles.",
        "crouched behind the car, shaking, until the sirens faded.",
        "jumped at every sound and refused to look at the window.",
    ],
    ("neutral", "neutral"): [
        "put the groceries on the counter and sorted them.",
        "parked the car in the usual spot behind the building.",
        "printed the report and stapled the pages together.",
        "measured the window frame before ordering the blinds.",
        "filled the kettle and set it on the stove.",
        "walked to the station and bought a return ticket.",
        "updated the spreadsheet with the figures from March.",
        "folded the laundry and put it in the drawer.",
        "checked the tire pressure before the long drive.",
        "watered the plants on the balcony after lunch.",
        "renewed the library card at the front desk.",
        "swept the garage floor and stacked the boxes.",
        "replaced the batteries in the kitchen clock.",
        "copied the address onto the envelope and sealed it.",
        "set the thermostat to twenty degrees for the night.",
        "wrote the shopping list on the back of a receipt.",
        "rinsed the brushes and left them to dry on the sill.",
        "took the bus to the clinic for the routine checkup.",
        "charged the laptop before packing it into the bag.",
        "labeled the jars and lined them up on the shelf.",
    ],
}


def build_emotion_v1() -> list[dict]:
    """Return the full, deterministic item list (subjects x predicates)."""
    items: list[dict] = []
    for (category, condition), preds in PREDICATES.items():
        for p_idx, pred in enumerate(preds):
            group = f"{category}_{condition}_{p_idx:02d}"
            for s_idx, subj in enumerate(SUBJECTS):
                items.append({
                    "id": f"{group}_s{s_idx:02d}",
                    "text": f"{subj} {pred}",
                    "subject": subj,
                    "group": group,            # predicate id: never split across train/test
                    "category": category,
                    "condition": condition,
                    "emotional": category != "neutral",
                })
    return items


def write_jsonl(items: list[dict], path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items)
    path.write_text(text, encoding="utf-8")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    path.with_suffix(".sha256").write_text(digest + "\n", encoding="utf-8")
    return digest


def read_jsonl(path: Path) -> tuple[list[dict], str]:
    raw = path.read_text(encoding="utf-8")
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return [json.loads(line) for line in raw.splitlines() if line.strip()], digest
