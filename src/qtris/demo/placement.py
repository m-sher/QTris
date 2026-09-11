import tensorflow as tf
from qtris.config import EnvConfig, ModelConfig
from qtris.data.placement_features import build_placement_inference
from qtris.search.placement_mcts import PlacementMCTS
from qtris.search.placement_search import descriptor_key_sequence
from TetrisEnv.PyTetrisEnv import PyTetrisEnv
from TetrisEnv.CB2BSearch import CB2BSearch
from TetrisEnv.Moves import Keys
from tf_agents.environments.tf_py_environment import TFPyEnvironment
import pygame
import numpy as np
import time

from qtris.demo.constants import PIECE_COLORS, PIECE_DISPLAY, READABLE_KEYS
from qtris.demo.loading import load_placement_checkpoint
from qtris.demo.panels import (
    MaxStatTracker,
    confirm_save,
    draw_bcg_panel,
    draw_board_area,
    draw_death_envelope,
    draw_info_panel,
    draw_step_counter,
    run_replay,
)
from qtris.demo.rendering import (
    colorize_attention_scores,
    colorize_piece_sidebar,
    compute_bcg_heatmaps,
    draw_garbage_bar,
)
from qtris.demo.utils import save_frames_as_video
from qtris.training.placement_az import _load_trace_pools

# Candidate enumeration: a wide, shallow search returns every legal root
# placement (with landing rows + key sequences); the model does the ranking.
search_depth = 2
beam_width = 512


def main(args):
    model_config, env_config = ModelConfig(), EnvConfig()
    max_len = model_config.max_len
    num_steps = args.max_game_steps
    p_model, search_config, mcts_return_scale = load_placement_checkpoint(
        args.checkpoint,
        sims=args.num_simulations,
        cpuct=args.c_puct,
        leaves=args.leaves_per_round,
        four_wide=args.four_wide,
        model_config=model_config,
    )
    p_model.summary()

    garbage_traces = None
    traces_dir = getattr(args, "garbage_traces", None)
    if traces_dir:
        pools = _load_trace_pools(traces_dir)
        tier = getattr(args, "trace_tier", None) or (list(pools)[-1] if pools else None)
        if tier not in pools:
            raise SystemExit(
                f"trace tier {tier!r} not found in {traces_dir} (have {list(pools)})"
            )
        garbage_traces = pools[tier]
        print(f"Trace garbage: tier {tier} ({len(garbage_traces)} traces)", flush=True)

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
    env = TFPyEnvironment(py_env)
    searcher = CB2BSearch()
    mcts = (
        PlacementMCTS(p_model, search_config)
        if search_config.num_simulations > 0
        else None
    )

    screen_w = 870
    screen_h = 800
    pygame.init()
    screen = pygame.display.set_mode((screen_w, screen_h))
    pygame.display.set_caption("Tetris")
    font = pygame.font.Font(None, 30)
    small_font = pygame.font.Font(None, 22)

    time_step = env.reset()

    frames = []
    attacks = []
    apps = []
    clears = []
    actions = []
    attack_rewards = []
    total_rewards = []
    current_b2b = []
    current_combo = []
    current_garbage = []
    value_ests = []
    max_stats = []

    death = 0
    running_attacks = 0
    running_clears = 0
    stat_tracker = MaxStatTracker()

    piece_display = PIECE_DISPLAY

    def draw_bottom_panel(surface, ind):
        draw_info_panel(
            surface,
            font,
            small_font,
            screen_w,
            [
                f"Attack Reward: {attack_rewards[ind]:0.2f}",
                f"Total Reward: {total_rewards[ind]:0.2f}",
                f"Value Est: {value_ests[ind]:0.2f}",
            ],
            [
                f"Attack: {int(attacks[ind])}",
                f"APP: {apps[ind]:0.2f}",
                f"Clear: {int(clears[ind])}",
                f"Current B2B: {current_b2b[ind]}",
                f"Current Combo: {current_combo[ind]}",
            ],
            max_stats[ind],
            actions[ind],
        )

    start = time.time()
    for t in range(num_steps):
        board = time_step.observation["board"]
        vis_board = time_step.observation.get("vis_board", None)
        b2b_combo_garbage = time_step.observation["b2b_combo_garbage"]
        pieces = time_step.observation["pieces"]
        attack = time_step.reward["attack"].numpy()[0]
        clear = time_step.reward["clear"].numpy()[0]
        attack_reward = time_step.reward["attack_reward"].numpy()[0]
        total_reward = time_step.reward["total_reward"].numpy()[0]

        current_b2b_val = py_env._scorer._b2b
        current_combo_val = py_env._scorer._combo
        current_garbage_val = py_env._get_total_garbage()
        max_stats.append(
            stat_tracker.update(current_b2b_val, current_combo_val, attack)
        )

        if time_step.is_last():
            death = t
            running_attacks = 0
            running_clears = 0
            stat_tracker.reset_episode()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return

        # Enumerate legal placements from the live search, then let the model rank.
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

        key_sequence, log_prob, action_index, scores = p_model.predict(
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
            # AlphaZero-style play: PUCT MCTS picks the move greedily by visit count
            # (the predict above is only for the attention panel + piece_scores).
            res = mcts.search([py_env], mcts_return_scale, 0.0)[0]
            if res["dead"]:
                forced = np.full(max_len, Keys.PAD, dtype=np.int64)
                forced[0], forced[1] = Keys.START, Keys.HARD_DROP
                key_sequence = tf.constant(forced[None], dtype=tf.int64)
            else:
                # Full descriptor (incl. landing_row) -> multi-landing pathfinder sequence.
                key_sequence = tf.constant(
                    descriptor_key_sequence(py_env, res["descriptor"], max_len)[None],
                    dtype=tf.int64,
                )
        elif not np.any(key_sequence.numpy()[0] == Keys.HARD_DROP):
            # No surviving placement (near-death): the env locks + scores only on a
            # HARD_DROP (else its `is_spin` is unbound), so commit a hard drop to top
            # out + auto-reset.
            forced = np.full(max_len, Keys.PAD, dtype=np.int64)
            forced[0], forced[1] = Keys.START, Keys.HARD_DROP
            key_sequence = tf.constant(forced[None], dtype=tf.int64)

        pieces_array = pieces.numpy()
        if pieces_array.ndim > 1:
            pieces_array = pieces_array[0]

        bcg_colored_heatmaps = compute_bcg_heatmaps(scores)
        colored_scores = colorize_attention_scores(scores, pieces_array, PIECE_COLORS)
        colored_sidebar = colorize_piece_sidebar(
            piece_display, pieces_array, PIECE_COLORS
        )
        garbage_surface = draw_garbage_bar(py_env, height=24, width=10)

        screen.fill((0, 0, 0))
        draw_board_area(
            screen,
            board,
            vis_board,
            colored_sidebar,
            colored_scores,
            garbage_surface,
            PIECE_COLORS,
        )
        draw_death_envelope(screen, py_env)
        draw_bcg_panel(
            screen,
            small_font,
            bcg_colored_heatmaps,
            [current_b2b_val, current_combo_val, current_garbage_val],
        )
        draw_step_counter(screen, font, t + 1, num_steps)

        readable_action = "".join(
            [READABLE_KEYS.get(k, "") for k in key_sequence.numpy()[0]]
        )

        actions.append(readable_action)

        running_attacks += attack
        running_clears += clear

        attacks.append(running_attacks)
        apps.append(running_attacks / (t - death + 1))
        clears.append(running_clears)
        attack_rewards.append(attack_reward)
        total_rewards.append(total_reward)
        value_ests.append(value_est)
        current_b2b.append(current_b2b_val)
        current_combo.append(current_combo_val)
        current_garbage.append(current_garbage_val)

        time_step = env.step(key_sequence)

        draw_bottom_panel(screen, -1)

        pygame.display.update()

        frames.append(pygame.surfarray.array3d(screen).swapaxes(0, 1))

    time_taken = time.time() - start

    print(f"Time taken: {time_taken:3.2f} seconds")
    print(f"Steps: {num_steps} | Time per step: {(time_taken / num_steps):1.3f}")
    if confirm_save(screen, font):
        save_frames_as_video(frames, "DemoPlacement.mp4")

    run_replay(screen, font, frames, num_steps, draw_bottom_panel)
