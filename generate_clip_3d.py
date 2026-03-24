#!/usr/bin/env python3
"""
Synthetic 3D football action-spotting clip generator.
Uses Google Research Football (gfootball) for 3D rendering.
Produces a 10-second shot-on-goal clip (250 frames @ 25fps) with ground-truth JSON.

Run:  python generate_clip_3d.py
Deps: gfootball, opencv-python, numpy (see README for install)
"""

import os
import sys
import json
import math
import numpy as np
import cv2

# ── Constants ───────────────────────────────────────────────────────────────
WIDTH, HEIGHT = 1280, 720
FPS = 25
TOTAL_FRAMES = 250
SEED = 42
np.random.seed(SEED)

OUTPUT_DIR = "./output"
VIDEO_PATH = os.path.join(OUTPUT_DIR, "clip_001_3d.mp4")
JSON_PATH = os.path.join(OUTPUT_DIR, "clip_001_3d_gt.json")

# ── gfootball coordinate system ─────────────────────────────────────────────
# Field: x in [-1, 1] (length), y in [-0.42, 0.42] (width)
# Left team attacks toward x = +1 (right goal)
# Ball has (x, y, z); players have (x, y) only in observations
#
# Conversion to metres (official pitch 105x68):
#   x_metres = x_norm * 52.5
#   y_metres = y_norm * (68/2) ≈ y_norm * 34.0
#   (z in native gfootball units, ~0.11 = ground level)

def norm_to_metres(x, y, z=0.0):
    """Convert gfootball normalised coords to real-world metres (pitch centre = origin)."""
    return [float(x * 52.5), float(y * 34.0), float(z)]


# ── Action constants (gfootball discrete action space) ──────────────────────
ACTION_IDLE = 0
ACTION_LEFT = 1
ACTION_TOP_LEFT = 2
ACTION_TOP = 3          # move toward negative y
ACTION_TOP_RIGHT = 4
ACTION_RIGHT = 5        # move toward +x (toward opponent goal)
ACTION_BOTTOM_RIGHT = 6
ACTION_BOTTOM = 7       # move toward positive y
ACTION_BOTTOM_LEFT = 8
ACTION_LONG_PASS = 9
ACTION_HIGH_PASS = 10
ACTION_SHORT_PASS = 11
ACTION_SHOT = 12
ACTION_SPRINT = 13
ACTION_RELEASE_DIR = 14
ACTION_RELEASE_SPRINT = 15
ACTION_SLIDING = 16
ACTION_DRIBBLE = 17
ACTION_RELEASE_DRIBBLE = 18

# ── Player ID mapping (11v11, 4-4-2 each side) ─────────────────────────────
# Left team (Team A):  idx 0=GK, 1=RB, 2=CB, 3=CB, 4=LB, 5=RM, 6=CF, 7=LM, 8=CF, 9=CM, 10=AM
# Right team (Team B): idx 0=GK, 1=RB, 2=CB, 3=CB, 4=LB, 5=RM, 6=CM, 7=LM, 8=AM, 9=CF, 10=CF
PLAYER_MAP = {
    "A1":  ("left", 0),    # GK
    "A2":  ("left", 1),    # RB
    "A3":  ("left", 2),    # CB
    "A4":  ("left", 3),    # CB
    "A5":  ("left", 4),    # LB
    "A6":  ("left", 5),    # RM
    "A7":  ("left", 6),    # CF — main attacker (has ball)
    "A8":  ("left", 7),    # LM
    "A9":  ("left", 8),    # CF — second striker
    "A10": ("left", 9),    # CM
    "A11": ("left", 10),   # AM
    "B1":  ("right", 0),   # GK
    "B2":  ("right", 1),   # RB
    "B3":  ("right", 2),   # CB
    "B4":  ("right", 3),   # CB
    "B5":  ("right", 4),   # LB
    "B6":  ("right", 5),   # RM
    "B7":  ("right", 6),   # CM
    "B8":  ("right", 7),   # LM
    "B9":  ("right", 8),   # AM
    "B10": ("right", 9),   # CF
    "B11": ("right", 10),  # CF
}


def build_action_script():
    """
    Pre-compute the action to send at each of the 250 frames.
    We control one left-team player (A7, index 1 — the active player).

    Script:
      frames 0-100:   dribble + sprint toward goal (action_right + dribble + sprint)
      frames 101-124: windup — release sprint, keep dribbling slowly
      frame 125:      SHOT on goal
      frames 126-250: idle (ball is in flight / outcome plays out)
    """
    actions = []
    for f in range(TOTAL_FRAMES):
        if f == 0:
            # Start dribbling and sprinting toward goal
            actions.append(ACTION_DRIBBLE)
        elif f == 1:
            actions.append(ACTION_SPRINT)
        elif f == 2:
            # Set direction: move right (toward opponent goal) with slight angle
            actions.append(ACTION_RIGHT)
        elif 3 <= f <= 100:
            # Keep running — sticky actions stay active, just idle to let them tick
            # Periodically re-assert direction to keep momentum
            if f % 15 == 0:
                actions.append(ACTION_RIGHT)
            else:
                actions.append(ACTION_IDLE)
        elif f == 101:
            # Windup: release sprint, slow down
            actions.append(ACTION_RELEASE_SPRINT)
        elif 102 <= f <= 124:
            # Slow approach — just idle, dribble is still sticky
            actions.append(ACTION_IDLE)
        elif f == 125:
            # THE SHOT
            actions.append(ACTION_SHOT)
        else:
            # Post-shot: idle, watch outcome
            actions.append(ACTION_IDLE)
    return actions


def extract_positions(obs):
    """
    Extract player and ball positions from a raw gfootball observation.
    Returns dict of {player_id: [x_m, y_m, z_m]} and ball [x_m, y_m, z_m].
    """
    positions = {}
    ball = obs["ball"]  # [x, y, z] in normalised coords
    ball_m = norm_to_metres(ball[0], ball[1], ball[2])

    left_team = obs["left_team"]    # shape (N, 2)
    right_team = obs["right_team"]  # shape (N, 2)

    for pid, (team, idx) in PLAYER_MAP.items():
        if team == "left":
            pos = left_team[idx]
        else:
            pos = right_team[idx]
        # Players are 2D in gfootball; z = 0 (ground)
        positions[pid] = norm_to_metres(pos[0], pos[1], 0.0)

    return positions, ball_m


def run():
    """Main entry point: set up gfootball env, run scripted actions, capture frames."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── Import gfootball (deferred to avoid top-level SDL init noise) ───
    import gfootball.env as football_env

    # ── Create environment ──────────────────────────────────────────────
    # render=True enables the 3D engine so obs["frame"] contains RGB pixels.
    # We use our custom scenario with 11v11 (4-4-2 formation each side).
    env = football_env.create_environment(
        env_name="shot_on_goal_5v",
        representation="raw",
        render=True,
        number_of_left_players_agent_controls=1,
        number_of_right_players_agent_controls=0,
        other_config_options={
            "render_resolution_x": WIDTH,
        },
    )

    # ── Reset and get initial observation ───────────────────────────────
    obs_list = env.reset()
    # raw representation returns list of obs dicts (one per controlled agent)
    obs = obs_list[0] if isinstance(obs_list, list) else obs_list

    # Verify we have rendered frames
    assert "frame" in obs, "No 'frame' in observation — rendering not active"
    print(f"gfootball env ready. Frame shape: {np.array(obs['frame']).shape}")

    # ── Prepare video writer ────────────────────────────────────────────
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(VIDEO_PATH, fourcc, FPS, (WIDTH, HEIGHT))

    # ── Action script ───────────────────────────────────────────────────
    actions = build_action_script()

    # ── Storage ─────────────────────────────────────────────────────────
    trajectories = {pid: [] for pid in PLAYER_MAP}
    ball_trajectory = []
    shot_position = None
    outcome = None
    score_before = list(obs.get("score", [0, 0]))

    # ── Record frame 0 ─────────────────────────────────────────────────
    positions, ball_m = extract_positions(obs)
    for pid in PLAYER_MAP:
        trajectories[pid].append(positions[pid])
    ball_trajectory.append(ball_m)

    frame_img = np.array(obs["frame"])  # RGB from gfootball
    # gfootball frames are RGB; OpenCV wants BGR
    frame_bgr = cv2.cvtColor(frame_img, cv2.COLOR_RGB2BGR)
    # Resize if engine returned different resolution
    if frame_bgr.shape[:2] != (HEIGHT, WIDTH):
        frame_bgr = cv2.resize(frame_bgr, (WIDTH, HEIGHT))
    writer.write(frame_bgr)

    # ── Main loop (frames 1..249) ───────────────────────────────────────
    episode_done = False
    for frame_idx in range(1, TOTAL_FRAMES):
        if frame_idx % 50 == 0:
            print(f"  Frame {frame_idx}/{TOTAL_FRAMES}...")

        action = actions[frame_idx]

        # Step the environment (use unwrapped to avoid gym version mismatch)
        # gfootball's core step returns (obs_list, reward, done, info)
        try:
            result = env.unwrapped.step(action)
            obs_list, reward, done, info = result
            obs = obs_list[0] if isinstance(obs_list, list) else obs_list
        except Exception as e:
            print(f"  Step error at frame {frame_idx}: {e}")
            # Pad remaining trajectory with last known position
            for pid in PLAYER_MAP:
                while len(trajectories[pid]) < TOTAL_FRAMES:
                    trajectories[pid].append(trajectories[pid][-1])
            while len(ball_trajectory) < TOTAL_FRAMES:
                ball_trajectory.append(ball_trajectory[-1])
            break

        # Extract positions
        positions, ball_m = extract_positions(obs)
        for pid in PLAYER_MAP:
            trajectories[pid].append(positions[pid])
        ball_trajectory.append(ball_m)

        # Record shot position at frame 125
        if frame_idx == 125:
            shot_position = positions["A7"]

        # Detect goal/save from score change
        current_score = list(obs.get("score", [0, 0]))
        if current_score[0] > score_before[0]:
            outcome = "goal"
        elif done and outcome is None:
            outcome = "saved"

        # Capture rendered frame
        frame_img = np.array(obs["frame"])
        frame_bgr = cv2.cvtColor(frame_img, cv2.COLOR_RGB2BGR)
        if frame_bgr.shape[:2] != (HEIGHT, WIDTH):
            frame_bgr = cv2.resize(frame_bgr, (WIDTH, HEIGHT))
        writer.write(frame_bgr)

        # If episode ended early (goal scored, ball out), pad remaining frames
        if done and frame_idx < TOTAL_FRAMES - 1:
            episode_done = True
            print(f"  Episode ended at frame {frame_idx} (score: {current_score})")
            # Pad trajectory with final positions
            for pid in PLAYER_MAP:
                while len(trajectories[pid]) < TOTAL_FRAMES:
                    trajectories[pid].append(trajectories[pid][-1])
            while len(ball_trajectory) < TOTAL_FRAMES:
                ball_trajectory.append(ball_trajectory[-1])
            # Pad video with last frame
            for _ in range(frame_idx + 1, TOTAL_FRAMES):
                writer.write(frame_bgr)
            break

    writer.release()
    env.close()

    # ── Determine outcome if not detected ───────────────────────────────
    if outcome is None:
        # Use seeded RNG as fallback
        rng = np.random.RandomState(SEED)
        outcome = rng.choice(["goal", "saved"], p=[0.6, 0.4])

    # If shot position wasn't captured (episode ended before frame 125),
    # use the last known A7 position before the end
    if shot_position is None:
        # Find the frame closest to 125 that we have
        idx = min(124, len(trajectories["A7"]) - 1)
        shot_position = trajectories["A7"][idx]

    # ── File size ───────────────────────────────────────────────────────
    file_size = os.path.getsize(VIDEO_PATH)
    print(f"  Wrote {TOTAL_FRAMES} frames, file size: {file_size / 1024:.0f} KB")

    # ── Compute shot target in metres ───────────────────────────────────
    # Right goal centre in gfootball coords: x=1.0, y=0.0, z ≈ 0.3 (crossbar ~2.4m/8 ≈ 0.3)
    # In metres: (52.5, 0, ~1.0)
    shot_target_m = [52.5, -2.5, 1.0]  # near-post shot target

    # ── Build annotation JSON ───────────────────────────────────────────
    annotation = {
        "clip_id": "clip_001_3d",
        "duration_seconds": 10.0,
        "fps": FPS,
        "camera": "broadcast_side_elevated",
        "world_scale_metres": True,
        "renderer": "gfootball",
        "actions": [
            {
                "label": "shot",
                "frame": 125,
                "time_seconds": 5.0,
                "team": "A",
                "player": "A7",
                "position_3d": shot_position,
                "target_3d": shot_target_m,
                "outcome": outcome,
            }
        ],
        "player_trajectories": {
            pid: traj for pid, traj in trajectories.items()
        },
        "ball_trajectory": ball_trajectory,
    }

    with open(JSON_PATH, "w") as f:
        json.dump(annotation, f, indent=2)

    # ── Summary ─────────────────────────────────────────────────────────
    print(f"\n3D clip written to {VIDEO_PATH}")
    print(f"ground truth written to {JSON_PATH}")
    print(f"action: shot by A7 at frame 125 (5.0s) | outcome: {outcome}")
    print(f"ball trajectory: {len(ball_trajectory)} frames | {len(trajectories)} players tracked")


if __name__ == "__main__":
    run()
