"""Run multiplayer rounds between controllers (bots or policies) and collect stats."""
from __future__ import annotations

import numpy as np

from .bots import History
from .game import TanksGame
from .params import mp_params


def play_round(controllers: dict, seed: int, params=None, record=None):
    """controllers: colour -> object with act(game, hist) -> bool. Returns (game, winners)."""
    p = params or mp_params(players=tuple(controllers))
    g = TanksGame(p, seed=seed)
    hist = History()
    while not g.done():
        hist.push(g)
        g.step(presses={c: ctl.act(g, hist) for c, ctl in controllers.items()})
        if record is not None:
            record(g)
    return g, g.winners()
