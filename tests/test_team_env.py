"""Checks for sim/team_env.py: reward accounting and that the aim features are correct (a feature-only scripted shooter is accurate)."""
import numpy as np
from sim.team_env import TeamEnv, KILL_R


def test_reward_accounting(n=30):
    env = TeamEnv(seed=1, shot_cost=0.0); rng = np.random.default_rng(0)
    for ep in range(n):
        env.reset(["idle", "random", "human", "ace"][ep % 4], 0.5); tot = 0.0; d = False
        while not d:
            o, r, d, info = env.step(rng.random(3) < 0.08); tot += r
        g, s = env.g, env.side
        assert info["kills"] == g.score[s] and info["deaths"] == g.score[1 - s], (info, g.score, s)
        term = {1: 1.0, -1: -1.0, 0: -0.2}[info["result"]]
        assert abs(tot - (term + KILL_R * (info["kills"] - info["deaths"]))) < 1e-6
    print("reward accounting ok")


def feature_shooter(o, rng):
    """Press (fire) when the would-hit feature says yes and ammo is left; otherwise keep spinning (released)."""
    hit = o["ene"][:, :, 11].max(1) > 0.5; ammo = o["self"][:, 12] > 0
    return hit & ammo


def test_feature_shooter(n=40):
    env = TeamEnv(seed=2, randomize=False, shot_cost=0.0); rng = np.random.default_rng(0); res = []
    for opp in ("idle", "human", "ace"):
        sh = k = w = 0
        for ep in range(n):
            o = env.reset(opp, 0.5); d = False
            while not d:
                o, r, d, info = env.step(feature_shooter(o, rng))
            sh += info["shots"]; k += info["kills"]; w += info["result"] == 1
        res.append((opp, k / max(sh, 1), w / n)); print(f"feature shooter vs {opp}: kills/shot {k / max(sh, 1):.2f}, win {w / n:.2f}")
    assert res[0][1] > 0.4, res


if __name__ == "__main__":
    test_reward_accounting(); test_feature_shooter()
