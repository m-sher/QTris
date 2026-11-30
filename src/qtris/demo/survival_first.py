"""Display a survival-first controller playing solo or in a two-player duel."""

from contextlib import ExitStack

import numpy as np
import pygame
from TetrisEnv import PyTetris1v1Env

from qtris.demo.constants import PIECE_COLORS
from qtris.survival.experiment import open_controller
from qtris.survival.game import MatchedEnv, PressureLaw, public_view, timed_choice


def main(args):
    duel = args.mode == "1v1"
    traces = ()
    if not duel and args.garbage_traces:
        from pathlib import Path

        path = Path(args.garbage_traces)
        if args.trace_tier:
            path /= args.trace_tier
        elif not any(path.glob("*.npy")):
            tiers = sorted(
                p for p in path.iterdir() if p.is_dir() and any(p.glob("*.npy"))
            )
            if tiers:
                path = tiers[-1]
        traces = tuple(sorted(path.glob("*.npy")))
        if not traces:
            raise ValueError(f"no traces in {path}")
    law = None if duel else PressureLaw(args.garbage_chance, traces)
    with ExitStack() as stack:
        if args.controller == "legacy-attention":
            from qtris.survival.legacy_attention import open_legacy_controllers

            paths = [args.checkpoint]
            bundle = getattr(args, "geometry_residual", None)
            residuals = [bundle]
            if duel:
                paths.append(args.opponent or args.checkpoint)
                residuals.append(bundle if args.opponent is None else None)
            players, _ = open_legacy_controllers(
                stack, *paths, geometry_residuals=residuals
            )
        else:
            players = [open_controller(stack, args.checkpoint, law=law)]
            if duel:
                players.append(open_controller(stack, args.opponent or args.checkpoint))
        if duel:
            game = PyTetris1v1Env(
                5, 50, args.max_game_steps, 15, False, args.seed - 1, 0
            )
            raw = game.reset().observation
            observations = [public_view(raw), public_view(raw, "opp_")]
        else:
            game = MatchedEnv(args.seed, law, args.max_game_steps)
            observations = [game.public()]
        pygame.init()
        stack.callback(pygame.quit)
        cell, width = 20, 244
        screen = pygame.display.set_mode((width * len(players), 530))
        pygame.display.set_caption(f"QTris · {args.controller.capitalize()}")
        font = pygame.font.Font(None, 23)
        clock = pygame.time.Clock()
        for step in range(args.max_game_steps):
            if any(event.type == pygame.QUIT for event in pygame.event.get()):
                return
            outcomes = [timed_choice(p, obs) for p, obs in zip(players, observations)]
            choices, actions, durations = zip(*outcomes)
            if any(action is None for action in actions):
                print(
                    "Controller failed to return an action",
                    [c.reason for c in choices],
                    durations,
                )
                return
            if duel:
                state = game.step(np.concatenate(actions))
                raw = state.observation
                observations = [public_view(raw), public_view(raw, "opp_")]
                ended = bool(state.is_last())
            else:
                lock = game.play(actions[0])
                observations, ended = [lock.observation], lock.died
            screen.fill((20, 22, 25))
            for i, (obs, choice) in enumerate(zip(observations, choices)):
                x = width * i + 10
                for row, col in np.argwhere(obs["board"][..., 0] != 0):
                    pygame.draw.rect(
                        screen,
                        PIECE_COLORS[8].tolist(),
                        (x + col * cell, 6 + row * cell, cell - 1, cell - 1),
                    )
                bank, combo, _ = obs["b2b_combo_garbage"].astype(int)
                screen.blit(
                    font.render(
                        f"Lock {step + 1}   B2B {bank}   Combo {combo}", True, "white"
                    ),
                    (x, 487),
                )
                screen.blit(font.render(choice.reason, True, "white"), (x, 510))
            pygame.display.flip()
            if ended:
                print(f"Game ended at lock {step + 1}")
                return
            clock.tick(12)
