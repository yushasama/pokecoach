from types import SimpleNamespace

import pytest

from deepmew_ex.coach.engine_setup import activate_engine

activate_engine(install=False)

from deepmew_ex.coach.session import GameSession


def observation(turn, seat, result=-1):
    return {
        'current': {
            'turn': turn,
            'yourIndex': seat,
            'result': result,
            'players': [
                {'hand': [] if seat == 0 else None,
                 'prize': []},
                {'hand': [] if seat == 1 else None,
                 'prize': []},
            ],
        },
        'select': None,
        'logs': [],
    }


@pytest.mark.parametrize('terminal_seat', [0, 1])
def test_final_board_uses_latest_state(terminal_seat):
    session = GameSession(
        [], [], 0,
        SimpleNamespace(label='Test AI'),
        None,
        ('Human deck', 'AI deck'),
    )

    session.last_view = observation(4, 0)
    session.observation = observation(
        5, terminal_seat, result=1
    )

    session.advance()
    view = session.view()

    assert view['result'] == 'loss'
    assert view['board']['turn'] == 5
    assert view['options'] == []
    assert view['coach'] is None
    assert view['board']['opponent']['hand'] is None


def test_active_game_preserves_human_view():
    session = GameSession(
        [], [], 0,
        SimpleNamespace(label='Test AI'),
        None,
        ('Human deck', 'AI deck'),
    )

    session.last_view = observation(4, 0)
    session.observation = observation(5, 1)

    view = session.view()

    assert view['result'] is None
    assert view['board']['turn'] == 4
    assert view['board']['opponent']['hand'] is None
