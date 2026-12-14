"""Display controllers that choose actions from public observations."""

from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np
import pygame
from TetrisEnv import PyTetris1v1Env

from qtris.demo.display import BACKGROUND
from qtris.demo.live_ui import (
    LiveGame,
    LivePlayer,
    draw_public_board,
    duel_result_label,
    resolve_placement_path,
    run_live,
    validate_budget,
)
from qtris.survival.experiment import open_controller
from qtris.survival.game import (
    DEADLINE_MS,
    MatchedEnv,
    PressureLaw,
    public_view,
    timed_choice,
)


def main(args):
    duel = args.mode == "1v1"
    public_mcts = args.controller == "public-mcts"
    planner = args.pc10_planner if public_mcts else None
    titles = {
        "legacy-attention": "Legacy attention",
        "public-mcts": "Public MCTS",
        "survival-first": "Survival first",
    }
    title = titles[args.controller]
    paths = None

    @contextmanager
    def open_game(overrides):
        nonlocal paths
        with ExitStack() as stack:
            if paths is None:
                resolve = (
                    Path.resolve
                    if args.controller == "survival-first"
                    else resolve_placement_path
                )
                requested = (
                    args.checkpoint,
                    getattr(args, "opponent", None) or args.checkpoint,
                )
                paths = tuple(
                    resolve(Path(path)) for path in requested[: 2 if duel else 1]
                )
            law = None if duel else _pressure_law(args)
            if public_mcts:
                sims, leaves = overrides
                validate_budget(sims, leaves, min_sims=0)
                player = _open_public(stack, args, paths[0], law, sims, leaves, planner)
                controllers = (player,)
                search = player.fallback.searcher if planner else player.searcher
                profile = search.cfg.num_simulations, search.cfg.leaves_per_round
                validate_budget(*profile, min_sims=0)
                model = (
                    f"Attention · {planner}" if planner else "Attention · anytime MCTS"
                )
                players = (LivePlayer("Player", paths[0], model, profile),)
            elif args.controller == "legacy-attention":
                from qtris.survival.legacy_attention import open_legacy_controllers

                bundle = getattr(args, "geometry_residual", None)
                residuals = (bundle, bundle if args.opponent is None else None)
                controllers, _ = open_legacy_controllers(
                    stack, *paths, geometry_residuals=residuals[: len(paths)]
                )
                players = _player_labels(paths, "Legacy attention")
            else:
                controllers = tuple(
                    open_controller(stack, path, law=law if index == 0 else None)
                    for index, path in enumerate(paths)
                )
                players = _player_labels(paths, "Survival-first policy")
            if duel:
                game = PyTetris1v1Env(
                    5, 50, args.max_game_steps, 15, False, args.seed - 1, 0
                )
                stack.callback(game.close)
                raw = game.reset().observation
                observations = [public_view(raw), public_view(raw, "opp_")]
                boards = (game._env1, game._env2)
            else:
                game = MatchedEnv(args.seed, law, args.max_game_steps)
                stack.callback(game.close)
                observations = [game.public()]
                boards = (game,)
            yield _make_game(
                game, controllers, players, boards, observations, args.max_game_steps
            )

    run_live(
        f"{title} · {'Duel' if duel else 'Solo'}",
        (376 * (2 if duel else 1), 604),
        open_game,
        pps=12,
        overrides=(args.num_simulations, args.leaves_per_round)
        if public_mcts
        else (None, None),
    )


def _pressure_law(args):
    traces = ()
    if trace_dir := getattr(args, "garbage_traces", None):
        path = Path(trace_dir)
        if tier := getattr(args, "trace_tier", None):
            path /= tier
        elif not any(path.glob("*.npy")):
            tiers = sorted(
                p for p in path.iterdir() if p.is_dir() and any(p.glob("*.npy"))
            )
            if tiers:
                path = tiers[-1]
        traces = tuple(sorted(path.glob("*.npy")))
        if not traces:
            raise ValueError(f"No traces in {path}")
    return PressureLaw(args.garbage_chance, traces)


def _player_labels(paths, model):
    names = ("Player 1", "Player 2") if len(paths) == 2 else ("Player",)
    return tuple(
        LivePlayer(name, path, model) for name, path in zip(names, paths, strict=True)
    )


def _open_public(stack, args, path, law, sims, leaves, planner):
    profile = dict(
        sims=sims,
        leaves=leaves,
        search_budget_ms=args.search_budget_ms,
        pc_prior_bonus=args.pc_prior_bonus,
        single_packet_limit=4 if law.chance and not law.traces else None,
    )
    if planner:
        if planner == "wildcard197-guarded":
            from qtris.survival.live_wildcard197 import (
                open_live_wildcard197 as open_pc10,
            )
        else:
            from qtris.survival.live_pc10 import open_live_pc10 as open_pc10

            profile["planner"] = planner
        controller = open_pc10(
            path,
            cap=args.max_game_steps,
            known_zero_garbage=not law.chance and not law.traces,
            **profile,
        )
    else:
        from qtris.survival.public_mcts import open_public_mcts

        controller = open_public_mcts(path, **profile)
    return stack.enter_context(controller)


def _make_game(game, controllers, players, boards, observations, horizon):
    duel = len(players) == 2
    canvas = pygame.Surface((376 * len(players), 604))
    font = pygame.font.Font(None, 23)
    steps = 0
    attack = [0] * len(players)

    def render():
        canvas.fill(BACKGROUND)
        for i, (env, obs) in enumerate(zip(boards, observations, strict=True)):
            draw_public_board(
                canvas, font, 376 * i, env._vis_board[-24:], obs, attack[i]
            )

    def advance():
        nonlocal observations, steps
        outcomes = [
            timed_choice(controller, obs)
            for controller, obs in zip(controllers, observations, strict=True)
        ]
        choices, actions, durations = zip(*outcomes)
        for i, action in enumerate(actions):
            if action is None:
                reason = (
                    "deadline exceeded"
                    if durations[i] > DEADLINE_MS
                    else "no playable action"
                )
                unit = "turn" if duel else "lock"
                raise RuntimeError(
                    f"{players[i].name}: {reason} at {unit} {steps + 1} "
                    f"({durations[i]:.1f} ms, {choices[i].reason})"
                )

        steps += 1
        if duel:
            state = game.step(np.concatenate(actions))
            raw = state.observation
            observations = [public_view(raw), public_view(raw, "opp_")]
            attack[0] += int(state.reward["attack"])
            attack[1] += int(state.reward["opp_attack"])
            result = duel_result_label(game.last_deaths) if state.is_last() else None
        else:
            lock = game.play(actions[0])
            observations = [lock.observation]
            attack[0] += lock.attack
            result = "Top-out" if lock.died else None

        render()
        live.detail = " · ".join(
            f"{choice.reason} ({duration:.1f} ms)"
            for choice, duration in zip(choices, durations, strict=True)
        )
        if result:
            return result
        return "Lock limit reached" if steps == horizon else None

    live = LiveGame(canvas, players, advance)
    render()
    return live
