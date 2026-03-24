# Custom scenario: 11v11 shot on goal.
# Ball starts with A7 (left CF, index 6) in attacking half.
# Positions in gfootball normalised coords: x in [-1,1], y in [-0.42,0.42].
# Left attacks toward x=+1 (right goal).
# Formation: 4-4-2 for both teams.

from . import *


def build_scenario(builder):
    builder.config().game_duration = 400  # enough steps for 250 frames
    builder.config().deterministic = False
    builder.config().offsides = False
    builder.config().end_episode_on_score = True
    builder.config().end_episode_on_out_of_play = True
    builder.config().end_episode_on_possession_change = False

    # Ball near A7's starting position (attacking half, central)
    builder.SetBallPosition(0.23, 0.0)

    # ── Left team (Team A — attacking, 4-4-2) ──────────────────────────
    builder.SetTeam(Team.e_Left)
    builder.AddPlayer(-1.0,   0.0,   e_PlayerRole_GK)  # idx 0:  A1  — GK
    builder.AddPlayer(-0.60, -0.25,  e_PlayerRole_RB)   # idx 1:  A2  — RB
    builder.AddPlayer(-0.60, -0.08,  e_PlayerRole_CB)   # idx 2:  A3  — CB
    builder.AddPlayer(-0.60,  0.08,  e_PlayerRole_CB)   # idx 3:  A4  — CB
    builder.AddPlayer(-0.60,  0.25,  e_PlayerRole_LB)   # idx 4:  A5  — LB
    builder.AddPlayer(-0.15, -0.25,  e_PlayerRole_RM)   # idx 5:  A6  — RM
    builder.AddPlayer( 0.23,  0.0,   e_PlayerRole_CF)   # idx 6:  A7  — CF (has ball, main attacker)
    builder.AddPlayer(-0.15,  0.25,  e_PlayerRole_LM)   # idx 7:  A8  — LM
    builder.AddPlayer( 0.34,  0.12,  e_PlayerRole_CF)   # idx 8:  A9  — CF (second striker)
    builder.AddPlayer(-0.10,  0.0,   e_PlayerRole_CM)   # idx 9:  A10 — CM
    builder.AddPlayer( 0.05,  0.0,   e_PlayerRole_AM)   # idx 10: A11 — AM

    # ── Right team (Team B — defending, 4-4-2) ─────────────────────────
    builder.SetTeam(Team.e_Right)
    builder.AddPlayer(-1.0,   0.0,   e_PlayerRole_GK)  # idx 0:  B1  — GK
    builder.AddPlayer(-0.70, -0.25,  e_PlayerRole_RB)   # idx 1:  B2  — RB
    builder.AddPlayer(-0.75, -0.08,  e_PlayerRole_CB)   # idx 2:  B3  — CB
    builder.AddPlayer(-0.75,  0.0,   e_PlayerRole_CB)   # idx 3:  B4  — CB
    builder.AddPlayer(-0.70,  0.25,  e_PlayerRole_LB)   # idx 4:  B5  — LB
    builder.AddPlayer(-0.50, -0.20,  e_PlayerRole_RM)   # idx 5:  B6  — RM
    builder.AddPlayer(-0.45,  0.0,   e_PlayerRole_CM)   # idx 6:  B7  — CM
    builder.AddPlayer(-0.50,  0.20,  e_PlayerRole_LM)   # idx 7:  B8  — LM
    builder.AddPlayer(-0.35,  0.0,   e_PlayerRole_AM)   # idx 8:  B9  — AM
    builder.AddPlayer(-0.25, -0.10,  e_PlayerRole_CF)   # idx 9:  B10 — CF
    builder.AddPlayer(-0.25,  0.10,  e_PlayerRole_CF)   # idx 10: B11 — CF
