from contextlib import closing, contextmanager
from dataclasses import replace

import numpy as np
import pygame
import tensorflow as tf
from TetrisEnv.CB2BSearch import CB2BSearch
from TetrisEnv.Moves import Keys
from TetrisEnv.PyTetrisEnv import PyTetrisEnv
from tf_agents.environments.tf_py_environment import TFPyEnvironment

from qtris.config import EnvConfig, ModelConfig
from qtris.data.placement_features import build_placement_inference
from qtris.demo.constants import PIECE_COLORS
from qtris.demo.display import BACKGROUND
from qtris.demo.live_ui import (
    LiveGame,
    LivePlayer,
    resolve_placement_path,
    run_live,
    validate_budget,
)
from qtris.demo.loading import load_placement_checkpoint
from qtris.demo.panels import (
    MaxStatTracker,
    draw_bcg_panel,
    draw_board_area,
    draw_death_envelope,
    draw_info_panel,
    draw_step_counter,
    generated_app,
)
from qtris.demo.rendering import (
    colorize_attention_scores,
    compute_bcg_heatmaps,
    draw_garbage_bar,
)
from qtris.demo.replay_player import play_recording
from qtris.search.placement_mcts import PlacementMCTS
from qtris.search.placement_search import descriptor_key_sequence
from qtris.training.placement_az import _load_trace_pools

# Candidate enumeration: a wide, shallow search returns every legal root
# placement (with landing rows + key sequences); the model does the ranking.
search_depth = 2
beam_width = 512


ACTION_LABELS = {
    Keys.HOLD: "Hold",
    Keys.TAP_LEFT: "Left",
    Keys.TAP_RIGHT: "Right",
    Keys.DAS_LEFT: "DAS-L",
    Keys.DAS_RIGHT: "DAS-R",
    Keys.CLOCKWISE: "CW",
    Keys.ANTICLOCKWISE: "CCW",
    Keys.ROTATE_180: "180",
    Keys.SOFT_DROP: "Soft",
    Keys.HARD_DROP: "Drop",
}


def main(args):
    model_config, env_config = ModelConfig(), EnvConfig()
    checkpoint = None
    loaded = None

    @contextmanager
    def open_game(overrides):
        nonlocal checkpoint, loaded
        if checkpoint is None:
            checkpoint = resolve_placement_path(args.checkpoint)
        if loaded is None:
            loaded = load_placement_checkpoint(
                checkpoint,
                sims=overrides[0],
                leaves=overrides[1],
                four_wide=args.four_wide,
                model_config=model_config,
            )
        model, base, scale = loaded
        sims, leaves = overrides
        config = replace(
            base,
            num_simulations=base.num_simulations if sims is None else sims,
            leaves_per_round=base.leaves_per_round if leaves is None else leaves,
        )
        validate_budget(config.num_simulations, config.leaves_per_round, min_sims=0)
        garbage_traces = None
        traces_dir = getattr(args, "garbage_traces", None)
        if traces_dir:
            pools = _load_trace_pools(traces_dir)
            tier = getattr(args, "trace_tier", None) or (
                list(pools)[-1] if pools else None
            )
            if tier not in pools:
                raise ValueError(
                    f"Trace tier {tier!r} missing in {traces_dir}: {list(pools)}"
                )
            garbage_traces = pools[tier]
            print(
                f"Trace garbage: tier {tier} ({len(garbage_traces)} traces)", flush=True
            )
        yield from _open_round(
            args,
            model_config,
            env_config,
            checkpoint,
            model,
            config,
            scale,
            garbage_traces,
        )

    frames = run_live(
        "Placement · Solo",
        (870, 800),
        open_game,
        overrides=(args.num_simulations, args.leaves_per_round),
    )
    if frames:
        play_recording(frames, "DemoPlacement.mp4")


def _open_round(
    args,
    model_config,
    env_config,
    checkpoint,
    p_model,
    search_config,
    mcts_return_scale,
    garbage_traces,
):
    max_len = model_config.max_len
    num_steps = args.max_game_steps
    four_wide = search_config.four_wide
    py_env = PyTetrisEnv(
        queue_size=model_config.queue_size,
        max_holes=env_config.max_holes,
        max_steps=num_steps,
        max_len=max_len,
        pathfinding=True,
        garbage_chance=getattr(args, "garbage_chance", 0.15),
        garbage_min=env_config.garbage_min,
        garbage_max=env_config.garbage_max,
        garbage_push_delay=env_config.garbage_push_delay,
        seed=args.seed,
        idx=0,
        num_row_tiers=model_config.num_row_tiers,
        garbage_traces=garbage_traces,
        four_wide=four_wide,
    )
    with closing(TFPyEnvironment(py_env)) as env:
        yield _make_game(
            env,
            py_env,
            p_model,
            search_config,
            mcts_return_scale,
            checkpoint,
            num_steps,
            max_len,
        )


def _make_game(
    env,
    py_env,
    p_model,
    search_config,
    mcts_return_scale,
    checkpoint,
    num_steps,
    max_len,
):
    four_wide = search_config.four_wide
    searcher = CB2BSearch()
    mcts = (
        PlacementMCTS(p_model, search_config)
        if search_config.num_simulations > 0
        else None
    )
    screen = pygame.Surface((870, 800))
    font = pygame.font.Font(None, 22)
    small_font = pygame.font.Font(None, 20)
    time_step = env.reset()

    frames = []
    episode_locks = running_attacks = running_clears = 0
    stat_tracker = MaxStatTracker()

    def draw_position(step, attention, heatmaps, inputs):
        observation = time_step.observation
        visible = observation.get("vis_board")
        board = (
            visible[0, ..., 0].numpy()
            if visible is not None
            else observation["board"][0, ..., 0].numpy().astype(np.int32) * 8
        )
        screen.fill(BACKGROUND)
        draw_board_area(
            screen,
            small_font,
            board,
            observation["pieces"].numpy()[0],
            attention,
            draw_garbage_bar(py_env, height=24, width=10),
        )
        draw_death_envelope(screen, py_env)
        draw_bcg_panel(screen, small_font, heatmaps, inputs)
        draw_step_counter(screen, small_font, step, num_steps)

    def advance():
        nonlocal time_step, episode_locks, running_attacks, running_clears
        if bool(time_step.is_last()):
            time_step = env.reset()
            episode_locks = running_attacks = running_clears = 0
            stat_tracker.reset_episode()

        board = time_step.observation["board"]
        b2b_combo_garbage = time_step.observation["b2b_combo_garbage"]
        pieces = time_step.observation["pieces"]
        inputs = (
            py_env._scorer._b2b,
            py_env._scorer._combo,
            py_env._get_total_garbage(),
        )
        queue = np.array([p.value for p in py_env._queue], dtype=np.int32)
        _ba, _bs, cand_actions, cand_scores, cand_seqs, cand_rows = (
            searcher.search_with_scores(
                board=py_env._board,
                active_piece=py_env._active_piece.piece_type.value,
                hold_piece=py_env._hold_piece.value,
                queue=queue,
                b2b=int(py_env._scorer._b2b),
                combo=int(py_env._scorer._combo),
                # The beam death-prunes on tallest column plus pending rows, and the 4-wide
                # walls sit one row under that line, so any pending count prunes everything.
                total_garbage=0 if four_wide else int(py_env._get_total_garbage()),
                garbage_push_delay=py_env._garbage_push_delay,
                search_depth=search_depth,
                beam_width=beam_width,
                max_len=max_len,
            )
        )
        placements, cand_mask, cand_sequences = build_placement_inference(
            cand_actions,
            cand_scores,
            cand_rows,
            cand_seqs,
            active_piece=py_env._active_piece.piece_type.value,
            hold_piece=py_env._hold_piece.value,
            queue0=int(queue[0]),
            row_norm=py_env._board.shape[0] - 1,
            max_len=max_len,
        )

        key_sequence, _, _, scores = p_model.predict(
            (
                board,
                pieces,
                b2b_combo_garbage,
                tf.constant(placements[None], dtype=tf.float32),
                tf.constant(cand_mask[None], dtype=tf.bool),
            ),
            greedy=True,
            cand_sequences=tf.constant(cand_sequences[None], dtype=tf.int64),
            temperature=1.0,
        )

        value_est = float(
            p_model.state_value(board, pieces, b2b_combo_garbage).numpy()[0, 0]
        )

        if mcts is not None:
            res = mcts.search([py_env], mcts_return_scale, 0.0)[0]
            if res["dead"]:
                forced = np.full(max_len, Keys.PAD, dtype=np.int64)
                forced[0], forced[1] = Keys.START, Keys.HARD_DROP
                key_sequence = tf.constant(forced[None], dtype=tf.int64)
            else:
                key_sequence = tf.constant(
                    descriptor_key_sequence(py_env, res["descriptor"], max_len)[None],
                    dtype=tf.int64,
                )
        elif not np.any(key_sequence.numpy()[0] == Keys.HARD_DROP):
            forced = np.full(max_len, Keys.PAD, dtype=np.int64)
            forced[0], forced[1] = Keys.START, Keys.HARD_DROP
            key_sequence = tf.constant(forced[None], dtype=tf.int64)

        heatmaps = compute_bcg_heatmaps(scores)
        attention = colorize_attention_scores(scores, pieces.numpy()[0], PIECE_COLORS)
        labels = []
        for key in key_sequence.numpy()[0]:
            if key in ACTION_LABELS:
                labels.append(ACTION_LABELS[key])
            if key == Keys.HARD_DROP:
                break

        before = py_env._step_num
        time_step = env.step(key_sequence)
        if py_env._step_num != before + 1:
            raise RuntimeError("Placement did not commit a lock")
        episode_locks += 1
        reward = time_step.reward
        attack = int(reward["attack"].numpy()[0])
        running_attacks += attack
        running_clears += int(reward["clear"].numpy()[0])
        attack_reward = reward["attack_reward"].numpy()[0]
        total_reward = reward["total_reward"].numpy()[0]
        scorer = py_env._scorer
        max_stats = stat_tracker.update(scorer._b2b, scorer._combo, attack)
        app = generated_app(running_attacks, episode_locks)
        draw_position(len(frames) + 1, attention, heatmaps, inputs)
        draw_info_panel(
            screen,
            font,
            small_font,
            [
                f"Attack reward   {attack_reward:.2f}",
                f"Total reward   {total_reward:.2f}",
                f"Value estimate   {value_est:+.2f}",
            ],
            [
                f"Locks   {episode_locks:,}   /   Lines   {running_clears:,}",
                f"Attack   {running_attacks:,}   /   APP   {app}",
                f"B2B   {scorer._b2b}   /   Combo   {scorer._combo}",
                f"Pending garbage   {py_env._get_total_garbage()}",
            ],
            max_stats,
            "  ".join(labels),
        )
        frames.append(pygame.surfarray.array3d(screen).swapaxes(0, 1))
        if len(frames) >= num_steps:
            return "Lock limit reached"
        game.detail = (
            "Episode ended · Next turn starts a new episode"
            if bool(time_step.is_last())
            else ""
        )
        return None

    critic = (
        "Attack/risk" if getattr(p_model, "risk_top", None) is not None else "Scalar"
    )
    mode = "MCTS" if mcts is not None else "greedy policy"
    player = LivePlayer(
        "Player",
        checkpoint,
        f"{critic} attention · {mode}",
        (search_config.num_simulations, search_config.leaves_per_round),
    )
    game = LiveGame(screen, (player,), advance, frames)
    draw_position(
        0,
        np.zeros((12, 5, 3), dtype=np.uint8),
        np.zeros((3, 12, 5, 3), dtype=np.uint8),
        (py_env._scorer._b2b, py_env._scorer._combo, py_env._get_total_garbage()),
    )
    draw_info_panel(
        screen,
        font,
        small_font,
        ["Attack reward   n/a", "Total reward   n/a", "Value estimate   n/a"],
        [
            "Locks   0   /   Lines   0",
            "Attack   0   /   APP   n/a",
            f"B2B   {py_env._scorer._b2b}   /   Combo   {py_env._scorer._combo}",
            f"Pending garbage   {py_env._get_total_garbage()}",
        ],
        (stat_tracker.episode, stat_tracker.run),
        "",
    )
    return game
