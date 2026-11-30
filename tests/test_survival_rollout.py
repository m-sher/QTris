import numpy as np
from TetrisEnv.CSurvivalRollout import CSurvivalRollout

from qtris.survival.controller import Controller
from qtris.survival.game import MatchedEnv, PressureLaw


def test_rollout_batch_matches_controller_and_real_key_playback():
    games = [MatchedEnv(seed, PressureLaw(), 8) for seed in (0, 5, 42)]
    controllers = [Controller() for _ in games]
    for game, controller, locks in zip(games, controllers, (0, 3, 7), strict=True):
        for _ in range(locks):
            position = controller.collect(game.public())
            candidate, _ = controller.select_fallback(position)
            controller.commit(position, candidate)
            assert not game.play(candidate.keys).died

    positions = [
        controller.collect(game.public())
        for controller, game in zip(controllers, games, strict=True)
    ]
    batch = CSurvivalRollout().enumerate(
        [position.features.board for position in positions],
        [position.observation.pieces for position in positions],
        [position.observation.b2b for position in positions],
        [position.observation.combo for position in positions],
    )

    for row, (game, position) in enumerate(zip(games, positions, strict=True)):
        assert position.coverage_complete
        members = range(batch.offsets[row], batch.offsets[row + 1])
        for i, candidate in zip(members, position.candidates, strict=True):
            keys = tuple(map(int, batch.keys[i][batch.keys[i] != 11]))
            assert keys == candidate.keys
            assert tuple(batch.moves[i]) == (candidate.is_hold, *candidate.placement)
            assert tuple(batch.effects[i]) == (
                candidate.b2b_bounds[0],
                candidate.after.scalars[1],
                candidate.after.scalars[5],
                candidate.attack_bounds[0],
                candidate.certainly_dies,
            )
            assert batch.board_cost[i] == candidate.board_cost
            assert np.array_equal(batch.next_pieces[i], candidate.after.pieces)
            unpacked = (batch.boards[i, :, None] >> np.arange(10)) & 1
            assert np.array_equal(unpacked, candidate.pre_push_board)

        for i in (members.start, members.stop - 1):
            branch = game.fork()
            played = branch.play(batch.keys[i].astype(np.int64))
            assert tuple(batch.effects[i]) == (
                played.bank,
                played.observation["b2b_combo_garbage"][1],
                played.lines,
                played.attack,
                played.died,
            )
            unpacked = (batch.boards[i, -24:, None] >> np.arange(10)) & 1
            assert np.array_equal(unpacked, played.observation["board"][..., 0] != 0)
