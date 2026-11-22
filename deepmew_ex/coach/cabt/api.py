"""PokéCoach bindings for the documented CABT protocol (matsuoinstitute.github.io/cabt/api.html)."""


import ctypes
import json
from dataclasses import dataclass, fields, is_dataclass
from enum import IntEnum
from functools import lru_cache
from types import UnionType
from typing import TypeVar, get_args, get_origin

from .sim import lib


class AreaType(IntEnum):
    DECK = 1
    HAND = 2
    DISCARD = 3
    ACTIVE = 4
    BENCH = 5
    PRIZE = 6
    STADIUM = 7
    ENERGY = 8
    TOOL = 9
    PRE_EVOLUTION = 10
    PLAYER = 11
    LOOKING = 12


class EnergyType(IntEnum):
    COLORLESS = 0
    GRASS = 1
    FIRE = 2
    WATER = 3
    LIGHTNING = 4
    PSYCHIC = 5
    FIGHTING = 6
    DARKNESS = 7
    METAL = 8
    DRAGON = 9
    RAINBOW = 10
    TEAM_ROCKET = 11


class CardType(IntEnum):
    POKEMON = 0
    ITEM = 1
    TOOL = 2
    SUPPORTER = 3
    STADIUM = 4
    BASIC_ENERGY = 5
    SPECIAL_ENERGY = 6


class SpecialConditionType(IntEnum):
    POISON = 0
    BURN = 1
    SLEEP = 2
    PARALYZE = 3
    CONFUSE = 4


class SelectType(IntEnum):
    MAIN = 0
    CARD = 1
    ATTACHED_CARD = 2
    CARD_OR_ATTACHED_CARD = 3
    ENERGY = 4
    SKILL = 5
    ATTACK = 6
    EVOLVE = 7
    COUNT = 8
    YES_NO = 9
    SPECIAL_CONDITION = 10


class SelectContext(IntEnum):
    MAIN = 0
    SETUP_ACTIVE_POKEMON = 1
    SETUP_BENCH_POKEMON = 2
    SWITCH = 3
    TO_ACTIVE = 4
    TO_BENCH = 5
    TO_FIELD = 6
    TO_HAND = 7
    DISCARD = 8
    TO_DECK = 9
    TO_DECK_BOTTOM = 10
    TO_PRIZE = 11
    NOT_MOVE = 12
    DAMAGE_COUNTER = 13
    DAMAGE_COUNTER_ANY = 14
    DAMAGE = 15
    REMOVE_DAMAGE_COUNTER = 16
    HEAL = 17
    EVOLVES_FROM = 18
    EVOLVES_TO = 19
    DEVOLVE = 20
    ATTACH_FROM = 21
    ATTACH_TO = 22
    DETACH_FROM = 23
    LOOK = 24
    EFFECT_TARGET = 25
    DISCARD_ENERGY_CARD = 26
    DISCARD_TOOL_CARD = 27
    SWITCH_ENERGY_CARD = 28
    DISCARD_CARD_OR_ATTACHED_CARD = 29
    DISCARD_ENERGY = 30
    TO_HAND_ENERGY = 31
    TO_DECK_ENERGY = 32
    SWITCH_ENERGY = 33
    SKILL_ORDER = 34
    ATTACK = 35
    DISABLE_ATTACK = 36
    EVOLVE = 37
    DRAW_COUNT = 38
    DAMAGE_COUNTER_COUNT = 39
    REMOVE_DAMAGE_COUNTER_COUNT = 40
    IS_FIRST = 41
    MULLIGAN = 42
    ACTIVATE = 43
    FIRST_EFFECT = 44
    MORE_DEVOLVE = 45
    COIN_HEAD = 46
    AFFECT_SPECIAL_CONDITION = 47
    RECOVER_SPECIAL_CONDITION = 48


class OptionType(IntEnum):
    NUMBER = 0
    YES = 1
    NO = 2
    CARD = 3
    TOOL_CARD = 4
    ENERGY_CARD = 5
    ENERGY = 6
    PLAY = 7
    ATTACH = 8
    EVOLVE = 9
    ABILITY = 10
    DISCARD = 11
    RETREAT = 12
    ATTACK = 13
    END = 14
    SKILL = 15
    SPECIAL_CONDITION = 16


class LogType(IntEnum):
    SHUFFLE = 0
    HAS_BASIC_POKEMON = 1
    TURN_START = 2
    TURN_END = 3
    DRAW = 4
    DRAW_REVERSE = 5
    MOVE_CARD = 6
    MOVE_CARD_REVERSE = 7
    SWITCH = 8
    CHANGE = 9
    PLAY = 10
    ATTACH = 11
    EVOLVE = 12
    DEVOLVE = 13
    MOVE_ATTACHED = 14
    ATTACK = 15
    HP_CHANGE = 16
    POISONED = 17
    BURNED = 18
    ASLEEP = 19
    PARALYZED = 20
    CONFUSED = 21
    COIN = 22
    RESULT = 23


@dataclass
class Card:
    id: int
    serial: int
    playerIndex: int


@dataclass
class Pokemon:
    id: int
    serial: int
    hp: int
    maxHp: int
    appearThisTurn: bool
    energies: list[EnergyType]
    energyCards: list[Card]
    tools: list[Card]
    preEvolution: list[Card]
    playerIndex: int | None = None


@dataclass
class PlayerState:
    active: list[Pokemon | None]
    bench: list[Pokemon]
    benchMax: int
    deckCount: int
    discard: list[Card]
    prize: list[Card | None]
    handCount: int
    hand: list[Card] | None
    poisoned: bool
    burned: bool
    asleep: bool
    paralyzed: bool
    confused: bool


@dataclass
class State:
    turn: int
    turnActionCount: int
    yourIndex: int
    firstPlayer: int
    supporterPlayed: bool
    stadiumPlayed: bool
    energyAttached: bool
    retreated: bool
    result: int
    stadium: list[Card]
    looking: list[Card | None] | None
    players: list[PlayerState]


@dataclass
class Option:
    type: OptionType
    number: int | None = None
    area: AreaType | None = None
    index: int | None = None
    playerIndex: int | None = None
    toolIndex: int | None = None
    energyIndex: int | None = None
    count: int | None = None
    inPlayArea: AreaType | None = None
    inPlayIndex: int | None = None
    attackId: int | None = None
    cardId: int | None = None
    serial: int | None = None
    specialConditionType: SpecialConditionType | None = None


@dataclass
class SelectData:
    type: SelectType
    context: SelectContext
    minCount: int
    maxCount: int
    remainDamageCounter: int
    remainEnergyCost: int
    option: list[Option]
    deck: list[Card] | None
    contextCard: Card | None
    effect: Card | None


@dataclass
class Log:
    type: LogType
    playerIndex: int | None = None
    hasBasicPokemon: bool | None = None
    cardId: int | None = None
    serial: int | None = None
    fromArea: int | None = None
    toArea: int | None = None
    cardIdActive: int | None = None
    serialActive: int | None = None
    cardIdBench: int | None = None
    serialBench: int | None = None
    cardIdBefore: int | None = None
    serialBefore: int | None = None
    cardIdAfter: int | None = None
    serialAfter: int | None = None
    cardIdTarget: int | None = None
    serialTarget: int | None = None
    attackId: int | None = None
    value: int | None = None
    putDamageCounter: bool | None = None
    isRecover: bool | None = None
    head: bool | None = None
    result: int | None = None
    reason: int | None = None


@dataclass
class Observation:
    select: SelectData | None
    logs: list[Log]
    current: State | None
    search_begin_input: str | None = None


@dataclass
class SearchState:
    observation: Observation
    searchId: int


@dataclass
class Skill:
    name: str
    text: str


@dataclass
class CardData:
    cardId: int
    name: str
    cardType: CardType
    retreatCost: int
    hp: int
    weakness: EnergyType | None
    resistance: EnergyType | None
    energyType: EnergyType
    basic: bool
    stage1: bool
    stage2: bool
    ex: bool
    megaEx: bool
    tera: bool
    aceSpec: bool
    evolvesFrom: str | None
    skills: list[Skill]
    attacks: list[int]


@dataclass
class Attack:
    attackId: int
    name: str
    text: str
    damage: int
    energies: list[EnergyType]


Record = TypeVar('Record')


@lru_cache(maxsize=None)
def _members(record: type) -> tuple[tuple[str, object], ...]:
    return tuple((field.name, field.type) for field in fields(record))


def _decode(kind: type[Record], value: object) -> Record:
    if value is None:
        return value
    if get_origin(kind) is UnionType:
        return _decode(get_args(kind)[0], value)
    if get_origin(kind) is list:
        element, = get_args(kind)
        return [_decode(element, item) for item in value]
    if is_dataclass(kind):
        return kind(**{name: _decode(field_type, value[name]) for name, field_type in _members(kind) if name in value})
    # CABT serializes enum values as integers, including sentinel values.
    return value


def to_observation_class(obs: dict) -> Observation:
    return _decode(Observation, obs)


_ints = ctypes.POINTER(ctypes.c_int)
_ptr = ctypes.c_void_p
_text = ctypes.c_char_p
for _name, _result, _arguments in (
    ('AllCard', _text, []),
    ('AllAttack', _text, []),
    ('AgentStart', _ptr, []),
    ('SearchBegin', _text, [_ptr, _text, ctypes.c_int, *([_ints] * 6), ctypes.c_int]),
    ('SearchStep', _text, [_ptr, ctypes.c_int64, _ints, ctypes.c_int]),
    ('SearchRelease', None, [_ptr, ctypes.c_int64]),
    ('SearchEnd', None, [_ptr]),
):
    _fn = getattr(lib, _name)
    _fn.restype, _fn.argtypes = _result, _arguments


def all_card_data() -> list[CardData]:
    return [_decode(CardData, card) for card in json.loads(lib.AllCard())]


def all_attack() -> list[Attack]:
    return [_decode(Attack, attack) for attack in json.loads(lib.AllAttack())]


@lru_cache(maxsize=1)
def _agent() -> int:
    pointer = lib.AgentStart()
    if not pointer:
        raise RuntimeError('CABT could not allocate a search agent')
    return pointer


def _cards(values: list[int]) -> ctypes.Array:
    return (ctypes.c_int * len(values))(*values)


def _state(response: bytes | None) -> SearchState:
    if not response:
        raise RuntimeError('CABT returned an empty search response')
    payload = json.loads(response)
    if payload['error']:
        raise ValueError(f"CABT search error {payload['error']}")
    return _decode(SearchState, payload['state'])


def search_begin(agent_observation: Observation, your_deck: list[int], your_prize: list[int], opponent_deck: list[int], opponent_prize: list[int], opponent_hand: list[int], opponent_active: list[int], manual_coin: bool = False) -> SearchState:
    obs = agent_observation
    if not obs.search_begin_input or obs.current is None or obs.select is None:
        raise ValueError('Search requires a live decision with a native search token')
    seat = obs.current.yourIndex
    own, other = obs.current.players[seat], obs.current.players[1 - seat]
    hidden_active = bool(other.active and other.active[0] is None)
    zones = (your_deck if obs.select.deck is None else [], your_prize, opponent_deck, opponent_prize, opponent_hand, opponent_active if hidden_active else [])
    counts = (own.deckCount if obs.select.deck is None else 0, len(own.prize), other.deckCount, len(other.prize), other.handCount, int(hidden_active))
    if any(len(zone) < count for zone, count in zip(zones, counts)):
        raise ValueError('A predicted card zone has too few cards for this observation')
    token = obs.search_begin_input.encode('ascii')
    return _state(lib.SearchBegin(_agent(), token, len(token), *(_cards(zone) for zone in zones), int(manual_coin)))


def search_step(search_id: int, select: list[int]) -> SearchState:
    return _state(lib.SearchStep(_agent(), search_id, _cards(select), len(select)))


def search_release(search_id: int) -> None:
    lib.SearchRelease(_agent(), search_id)


def search_end() -> None:
    lib.SearchEnd(_agent())
