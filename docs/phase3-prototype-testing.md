# Phase 3 — Prototype Testing and Improvements

Contributor: Sara Tfaili
Course: CECS 451 — Team 6
Date: December 2026

## Objective

Improve prototype reliability, gameplay consistency,
deck management, and coaching accuracy before the
final demonstration.

## Bug Fixes

### 1. Deck Storage
- Prevented filename collisions between different deck names.
- Prevented accidental deletion of unrelated decks.
- Preserved the ability to update existing decks.
- Added 3 regression tests.

### 2. AI Worker Reliability
- Added a 30-second response timeout.
- Terminated unresponsive AI workers.
- Used the existing greedy fallback when an AI worker fails.
- Added 5 regression tests.

### 3. Final Game State
- Corrected outdated board information after matches end.
- Preserved player privacy and normal gameplay observations.
- Added 3 regression tests.

### 4. Rainbow Energy
- Prioritized exact typed energy matches before Rainbow Energy.
- Corrected energy requirement calculations.
- Added 6 regression tests.

## Automated Testing Results

| Testing Stage | Passed | Failed |
|---|---:|---:|
| Original baseline | 11 | 0 |
| Deck storage fix | 14 | 0 |
| AI timeout fix | 19 | 0 |
| Final game state fix | 22 | 0 |
| Rainbow Energy fix | 28 | 0 |

Final test suite: 28 passed in 3.81 seconds.

Run the tests using:

    python -m pytest tests/coach/ -v

## Manual Integration Testing

The updated prototype was manually tested on macOS
using Python 3.12.16.

Verified functionality:
- Deck creation, saving and deletion.
- Deck filename collision handling.
- Match initialization.
- AI opponent responses.
- Coaching recommendations and explanations.
- Manual and recommended gameplay actions.
- Coaching hint controls.
- Match completion and final board display.
- Starting a new match.

All manual checks were reported successful.

## Scope and Limitations

No AI models were retrained or replaced.
The existing seventh-place competition agent remains
the coach. PPO integration remains outside the final
prototype scope.

The automated tests validate prototype functionality
and regression scenarios, not overall AI model strength.
