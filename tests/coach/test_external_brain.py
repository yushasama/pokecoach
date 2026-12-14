import subprocess
import sys
import time

import pytest

from deepmew_ex.coach.engine_setup import activate_engine

activate_engine(install=False)

from deepmew_ex.coach import brains


@pytest.fixture
def make_brain():
    workers = []

    def create(script, cls=brains.ExternalBrain):
        brain = cls.__new__(cls)
        brain.label = 'Test AI'
        brain.response_timeout = 0.5
        brain.advice = None
        brain.proc = subprocess.Popen(
            [sys.executable, '-u', '-c', script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        workers.append(brain)
        return brain

    yield create

    for brain in workers:
        brain.close()


def test_external_brain_normal_response(make_brain):
    brain = make_brain(
        "import sys; "
        "sys.stdin.readline(); "
        "print('{\"ok\": [0]}', flush=True)"
    )
    assert brain.ask({}) == [0]


def test_external_brain_times_out(make_brain):
    brain = make_brain("import time; time.sleep(60)")

    start = time.monotonic()

    with pytest.raises(TimeoutError, match='timed out'):
        brain.ask({})

    assert time.monotonic() - start < 5
    assert brain.proc.poll() is not None


def test_external_brain_falls_back(make_brain, monkeypatch):
    brain = make_brain("import time; time.sleep(60)")
    monkeypatch.setattr(brains, 'greedy', lambda obs: [0])

    assert brain.act({}) == [0]
    assert brain.proc.poll() is not None

    # Subsequent moves should immediately use fallback.
    assert brain.act({}) == [0]


def test_external_coach_falls_back(make_brain, monkeypatch):
    coach = make_brain(
        "import time; time.sleep(60)",
        brains.ExternalCoach,
    )

    monkeypatch.setattr(brains, 'greedy', lambda obs: [0])

    advice = coach.advise({})

    assert advice.pick == [0]
    assert 'fallback' in advice.source
    assert coach.proc.poll() is not None


def test_external_brain_reset_failure(make_brain, monkeypatch):
    brain = make_brain("import time; time.sleep(60)")
    monkeypatch.setattr(brains, 'greedy', lambda obs: [0])

    brain.reset()

    assert brain.proc.poll() is not None
    assert brain.act({}) == [0]
