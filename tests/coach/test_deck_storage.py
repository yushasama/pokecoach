from deepmew_ex.coach.engine_setup import activate_engine
from deepmew_ex.experiments.config import PROJECT_ROOT

activate_engine(install=False)

from deepmew_ex.coach.decks import DeckStore
from deepmew_ex.coach.labels import read_deck


def test_colliding_deck_names_do_not_overwrite(tmp_path):
    deck = read_deck(PROJECT_ROOT / 'source/deck.csv')
    store = DeckStore(tmp_path, {})

    store.save('Fire Deck', deck)
    store.save('Fire-Deck', deck)

    assert store.saved() == {
        'Fire Deck': deck,
        'Fire-Deck': deck,
    }


def test_deleting_unknown_name_preserves_existing_deck(tmp_path):
    deck = read_deck(PROJECT_ROOT / 'source/deck.csv')
    store = DeckStore(tmp_path, {})

    store.save('Fire Deck', deck)
    store.delete('Fire-Deck')

    assert store.saved() == {'Fire Deck': deck}


def test_saving_same_name_updates_existing_deck(tmp_path):
    deck = read_deck(PROJECT_ROOT / 'source/deck.csv')
    store = DeckStore(tmp_path, {})

    store.save('Fire Deck', deck)
    updated = list(reversed(deck))
    store.save('Fire Deck', updated)

    assert store.saved() == {'Fire Deck': updated}
    assert len(list(tmp_path.glob('*.json'))) == 1
