"""Display two placement agents playing a duel."""

from contextlib import closing, contextmanager
from dataclasses import replace

import numpy as np
import pygame
import tensorflow as tf
from TetrisEnv.Moves import Keys
from TetrisEnv.PyTetris1v1Env import PyTetris1v1Env
from tf_agents.environments.tf_py_environment import TFPyEnvironment

from qtris.config import EnvConfig, ModelConfig
from qtris.demo.display import BACKGROUND, MUTED
from qtris.demo.live_ui import (
    LiveGame,
    LivePlayer,
    duel_result_label,
    resolve_placement_path,
    run_live,
    validate_budget,
)
from qtris.demo.loading import load_placement_checkpoint
from qtris.demo.panels import (
    draw_death_envelope,
    draw_garbage_meter,
    draw_metric_card,
    draw_piece_queue,
    draw_playfield,
    generated_app,
)
from qtris.demo.rendering import draw_garbage_bar
from qtris.demo.replay_player import play_recording
from qtris.demo.utils import FrameStore
from qtris.search.placement_mcts import PlacementMCTS
from qtris.search.placement_search import descriptor_key_sequence


def main(args):
    model_config, env_config = ModelConfig(), EnvConfig()
    checkpoints = None
    loaded = None

    @contextmanager
    def open_game(overrides):
        nonlocal checkpoints, loaded
        if checkpoints is None:
            checkpoints = tuple(
                map(resolve_placement_path, (args.checkpoint, args.opponent))
            )
        if loaded is None:
            loaded = tuple(
                load_placement_checkpoint(
                    path,
                    sims=overrides[0],
                    leaves=overrides[1],
                    model_config=model_config,
                )
                for path in checkpoints
            )
        players = []
        searchers = []
        for side, (checkpoint, (net, base, scale)) in enumerate(
            zip(checkpoints, loaded, strict=True), 1
        ):
            sims, leaves = overrides
            cfg = replace(
                base,
                num_simulations=base.num_simulations if sims is None else sims,
                leaves_per_round=base.leaves_per_round if leaves is None else leaves,
            )
            validate_budget(cfg.num_simulations, cfg.leaves_per_round, min_sims=1)
            critic = (
                "Attack/risk"
                if getattr(net, "risk_top", None) is not None
                else "Scalar"
            )
            players.append(
                LivePlayer(
                    f"Player {side}",
                    checkpoint,
                    f"{critic} attention · MCTS",
                    (cfg.num_simulations, cfg.leaves_per_round),
                )
            )
            searchers.append((PlacementMCTS(net, cfg), scale))
        yield from _open_round(
            args, model_config, env_config, tuple(players), searchers
        )

    frames = run_live(
        "Placement · Duel",
        (850, 763),
        open_game,
        min_sims=1,
        overrides=(args.num_simulations, args.leaves_per_round),
    )
    if frames:
        play_recording(frames, "DemoPlacement1v1.mp4")


def _open_round(args, model_config, env_config, players, searchers):
    queue_size, max_len = model_config.queue_size, model_config.max_len
    num_steps, seed = args.max_game_steps, args.seed
    py_env = PyTetris1v1Env(
        queue_size=queue_size,
        max_holes=env_config.max_holes,
        max_steps=num_steps,
        max_len=max_len,
        pathfinding=True,
        seed=seed,
        idx=0,
        num_row_tiers=model_config.num_row_tiers,
    )
    with closing(TFPyEnvironment(py_env)) as env:
        env.reset()
        yield _make_game(
            env, py_env, players, searchers, queue_size, max_len, num_steps
        )


def _make_game(env, py_env, players, searchers, queue_size, max_len, num_steps):
    (mcts1, p1_scale), (mcts2, p2_scale) = searchers
    screen = pygame.Surface((850, 763))
    font = pygame.font.Font(None, 24)
    small_font = pygame.font.Font(None, 20)
    big_font = pygame.font.Font(None, 36)

    frames = FrameStore(screen)
    attacks = [0, 0]
    winner = None

    def mcts_keys(sub_env, mcts, return_scale):
        result = mcts.search([sub_env], return_scale, 0.0)[0]
        if result["dead"]:
            keys = np.full(max_len, Keys.PAD, dtype=np.int64)
            keys[0], keys[1] = Keys.START, Keys.HARD_DROP
        else:
            keys = descriptor_key_sequence(sub_env, result["descriptor"], max_len)
        return tf.constant(keys[None], dtype=tf.int64), result.get("value")

    def draw_side(sub_env, index, step, value):
        board_x, queue_x, meter_x, card_x, color = (
            (35, 285, 10, 10, (126, 203, 255))
            if index == 0
            else (565, 440, 815, 440, (255, 176, 135))
        )
        y = 28
        pieces = [
            sub_env._active_piece.piece_type.value,
            sub_env._hold_piece.value,
            *(piece.value for piece in sub_env._queue),
        ][: queue_size + 2]
        draw_playfield(screen, sub_env._vis_board[-24:], board_x, y)
        draw_piece_queue(screen, small_font, pieces, queue_x, y)
        draw_garbage_meter(screen, draw_garbage_bar(sub_env), meter_x, y)
        draw_death_envelope(screen, sub_env, board_x, y)
        name = small_font.render(f"PLAYER {index + 1}", True, color)
        name_rect = (
            name.get_rect(topleft=(10, 7))
            if index == 0
            else name.get_rect(topright=(840, 7))
        )
        screen.blit(name, name_rect)
        estimate = f"{value:+.2f}" if value is not None else "n/a"
        scorer = sub_env._scorer
        draw_metric_card(
            screen,
            font,
            small_font,
            pygame.Rect(card_x, 639, 400, 114),
            f"Player {index + 1} diagnostics",
            [
                f"Attack   {attacks[index]:,}   /   APP   "
                f"{generated_app(attacks[index], step)}",
                f"B2B   {scorer._b2b}   /   Combo   {scorer._combo}",
                f"Pending garbage   {sub_env._get_total_garbage()}",
                f"Pre-turn value   {estimate}",
            ],
            color,
        )

    def render(step, values):
        screen.fill(BACKGROUND)
        turn_label = font.render(f"Turn {step}/{num_steps}", True, MUTED)
        screen.blit(turn_label, turn_label.get_rect(midtop=(425, 5)))
        draw_side(py_env._env1, 0, step, values[0])
        draw_side(py_env._env2, 1, step, values[1])
        if winner:
            win_text = big_font.render(winner, True, (255, 255, 0))
            screen.blit(win_text, ((850 - win_text.get_width()) // 2, 328))

    def advance():
        nonlocal winner
        p1_keys, p1_value = mcts_keys(py_env._env1, mcts1, p1_scale)
        p2_keys, p2_value = mcts_keys(py_env._env2, mcts2, p2_scale)
        time_step = env.step(tf.concat([p1_keys, p2_keys], axis=-1))
        attacks[0] += int(time_step.reward["attack"].numpy()[0])
        attacks[1] += int(time_step.reward["opp_attack"].numpy()[0])

        if bool(time_step.is_last()):
            winner = duel_result_label(py_env.last_deaths)

        render(len(frames) + 1, (p1_value, p2_value))
        frames.capture(screen)
        return winner

    render(0, (None, None))
    return LiveGame(screen, players, advance, frames)
