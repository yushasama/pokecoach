from pathlib import Path

import pytest

from deepmew_ex.coach.engine_setup import ADAPTER, activate_engine
from deepmew_ex.experiments.config import PROJECT_ROOT

activate_engine(install=False)

from cg import api, game
from deepmew_ex.datasets.v2.contract import load_contract


def test_github_runtime_schema_and_catalog() -> None:
    assert Path(api.__file__).read_bytes() == ADAPTER.read_bytes()
    pool = api.all_card_data()
    assert len(pool) == max(card.cardId for card in pool) == 1267
    assert max(attack.attackId for attack in api.all_attack()) == 1556
    contract = load_contract()
    assert contract.log_names[api.LogType.ATTACK] == 'attack'
    assert 'playerIndex' in contract.observation_fields['Pokemon']


def test_search_branches_then_live_game_advances() -> None:
    deck = list(map(int, (PROJECT_ROOT / 'source/deck.csv').read_text().split()))
    observation, _ = game.battle_start(deck, deck)
    try:
        obs = api.to_observation_class(observation)
        assert obs.current.players[1 - obs.current.yourIndex].hand is None
        with pytest.raises(ValueError, match='too few'):
            api.search_begin(obs, [], [], [], [], [], [])
        root = api.search_begin(obs, deck, [], deck, [], [], [])
        try:
            first = api.search_step(root.searchId, [0])
            second = api.search_step(root.searchId, [1])
            assert first.searchId != second.searchId
            api.search_release(first.searchId)
        finally:
            api.search_end()
        assert game.battle_select([0])['current'] is not None
    finally:
        game.battle_finish()
