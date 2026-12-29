"""The 512-token vocabulary of the synthetic task language."""

from __future__ import annotations

from typing import Final

SPECIAL: Final = ["<pad>", "<bos>", ".", "?Q", "=", "“", "”", "or"]
NEGATIONS: Final = ["not", "no", "never", "without"]
DIGITS: Final = [str(d) for d in range(10)]
MONTHS: Final = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
YEARS: Final = [str(y) for y in range(1990, 2010)]
COLOURS: Final = ["red", "blue", "green", "white", "black", "amber"]
ORDINALS: Final = ["one", "two", "three"]
VERBS: Final = ["code", "of", "is", "count", "copy", "obey", "say", "sign", "give", "pick"]
STARTERS: Final = ["The", "A", "Then", "Later", "Once", "Here", "Soon", "Rule"]
NAMES: Final = (
    "Ada Bela Cyrus Dora Emil Freya Goran Hana Igor Jana Karim Lena Milo Nadia Oskar Petra Quinn Rosa "
    "Sven Tilda Umar Vera Wanda Xenia Yusuf Zora Anton Brita Carlo Delia Elias Fiona Gustav Helga Ivana "
    "Jonas Klara Lars Mina Nils Olga Pavel Ramon Selma Tomas Ulla Viktor Wilma"
).split()
ITEMS: Final = (
    "cup box lamp chair scarf bottle kite drum glove ribbon tile bucket button ladder wagon pillow".split()
)
WORDS: Final = (
    "able about above across after again age ago air along also always among amount angle animal answer "
    "apple area arm around arrive art ask autumn away baby back bake ball band bank bar barn base "
    "basket bath bay beach bean bear beat bed bee before begin behind bell belong below bench beside "
    "best better between big bird bit boat body bone book border both bowl branch brave bread break "
    "breeze bridge bright bring broad brook brush build burn bus busy butter cake call calm camp canal "
    "candle care carry cart case castle catch cause cave cedar chain chalk chance change chart cheese "
    "cherry chest choose circle city clay clean clear climb clock close cloth cloud coast coat coin "
    "cold collect common cook cool copper corn corner cotton cover cow craft crane creek crop cross "
    "crowd crown cry curve daily dance dark dawn day deep deer desk dig dinner dish distant door down "
    "draw dream dress drift drink drive drop dry duck dust each early earth east easy eat edge egg "
    "empty end engine enter even evening every eye face fair fall family far farm fast father feather "
    "feed feel fence fern ferry few field fill find fine finger fire fish flag flat float floor flour "
    "flow flower fly fog fold follow food foot forest forget fork form fort fox free fresh friend frog "
    "front frost fruit full game garden gate gather gentle glass goat gold good grain grass grow guard "
    "guest guide hall hammer hand harbour hard harvest hat hay hear heart heat heavy hedge help hen "
    "high hill hold hole home honey hope horse hour house hunt ice ink inn iron island ivy jar join "
    "journey jump keep kettle key kind kitchen knee knock know lake land lane large last late laugh "
    "leaf learn leave left lemon letter level light line listen little log long look loud low lunch "
    "make many map maple market meadow meal meet melt metal middle mild milk mill mirror mist moon moss "
    "moth mountain mouse mouth move music nail narrow near neck needle nest net new next night noise "
    "noon north nose nut oak oar oat ocean oil old olive onion open orange orchard order oven owl own "
    "paint pair palm pan paper park part"
).split()

_FIXED: Final = [
    *SPECIAL,
    *NEGATIONS,
    *DIGITS,
    *MONTHS,
    *YEARS,
    *COLOURS,
    *ORDINALS,
    *VERBS,
    *STARTERS,
    *NAMES,
    *ITEMS,
]
SIZE: Final = 512
FILLER: Final = WORDS[: SIZE - len(_FIXED)]
TOKENS: Final[tuple[str, ...]] = (*_FIXED, *FILLER)
INDEX: Final[dict[str, int]] = {token: i for i, token in enumerate(TOKENS)}

if len(TOKENS) != SIZE or len(INDEX) != SIZE:
    raise RuntimeError(f"vocabulary has {len(TOKENS)} tokens, {len(INDEX)} distinct; expected {SIZE}")

PAD, BOS, STOP, ASK, EQUALS = (INDEX[t] for t in ("<pad>", "<bos>", ".", "?Q", "="))


def encode(text: str) -> list[int]:
    """Token ids of a whitespace-separated text."""
    return [INDEX[t] for t in text.split()]


def decode(ids: list[int]) -> str:
    """Whitespace-separated text of ``ids``."""
    return " ".join(TOKENS[i] for i in ids)
