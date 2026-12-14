#!/usr/bin/env -S uv run --no-sync python
"""Run the Washing Machine player with the local Triangle harness."""

import sys
from contextlib import redirect_stdout
from pathlib import Path

from qtris.search.washing_machine import WASH_MAX_KEYS, WashingMachine


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tetrio"))
    from _bot import TriangleBot, make_bot_env

    class WashingBot(TriangleBot):
        def _predict_keys(self, env):
            obs = env._create_observation()
            return obs, self._model.triangle_keys(obs)

    with redirect_stdout(sys.stderr):
        env = make_bot_env(5, WASH_MAX_KEYS)
        env.reset()
        bot = WashingBot(env, WashingMachine(), 5, WASH_MAX_KEYS)
        bot.warmup(iters=1)
    bot.run()


if __name__ == "__main__":
    main()
