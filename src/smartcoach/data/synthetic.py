"""SYNTHETIC - not for reporting
Synthetic possession data generation for SmartCoach AI.
"""

import yaml
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, Dict, List
from smartcoach.schema import Possession, LabelSource, Context


def load_synthetic_config(config_path: str = "configs/synthetic.yaml") -> dict:
    """Load synthetic data generation configuration."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def _generate_isolation(rng: np.random.Generator, T: int) -> Tuple[np.ndarray, Dict]:
    """
    Generate isolation possession.
    Ball-handler (index 0) holds ball on one side, 4 other players stand far away.
    Returns trajectory [T, 11, 2] and meta dict.
    """
    trajectory = np.zeros((T, 11, 2))
    # Choose random side: left or right
    side = rng.choice([-1, 1])  # -1 for left, 1 for right
    # Ball-handler starts near the side line, moves slowly
    x_start = 10 * side  # near left or right sideline
    y_start = rng.uniform(10, 40)  # along y-axis
    # Ball-handler trajectory: slight random walk
    ball_handler_speed = rng.uniform(0.0, 2.0)  # ft/s
    dt = 1.0 / 25.0  # original FPS
    for t in range(T):
        dx = rng.normal(0, ball_handler_speed * dt * 0.5)  # small random movement
        dy = rng.normal(0, ball_handler_speed * dt * 0.5)
        x_start += dx
        y_start += dy
        # Keep within court
        x_start = np.clip(x_start, 0, 94)
        y_start = np.clip(y_start, 0, 50)
        trajectory[t, 0] = [x_start, y_start]  # ball-handler
        # Ball is with ball-handler (same position)
        trajectory[t, 10] = [x_start, y_start]  # ball
        # Other 4 players (indices 2-5) stand still at random positions away from ball-handler
        for i in range(2, 6):
            if t == 0:
                # Initialize positions away from ball-handler
                offset_x = rng.uniform(15, 25) * side
                offset_y = rng.uniform(-15, 15)
                trajectory[t, i] = [x_start + offset_x, y_start + offset_y]
            else:
                trajectory[t, i] = trajectory[t-1, i]  # stand still
        # Remaining players (indices 6-9) also stand still
        for i in range(6, 10):
            if t == 0:
                offset_x = rng.uniform(15, 25) * side
                offset_y = rng.uniform(-15, 15)
                trajectory[t, i] = [x_start + offset_x, y_start + offset_y]
            else:
                trajectory[t, i] = trajectory[t-1, i]
    # Meta: ball_handler_idx=0, no screener in isolation
    meta = {
        'ball_handler_idx': 0,
        'screener_idx': None,
        'attack_direction': side  # 1 for right, -1 for left
    }
    return trajectory, meta


def _generate_pick_and_roll(rng: np.random.Generator, T: int) -> Tuple[np.ndarray, Dict]:
    """
    Generate pick-and-roll possession.
    Ball-handler and screener start together, screener sets screen then rolls/pops.
    """
    trajectory = np.zeros((T, 11, 2))
    side = rng.choice([-1, 1])
    # Initial positions: ball-handler and screener near the side line
    x_start = 15 * side
    y_start = rng.uniform(20, 30)
    # Ball-handler: dribbles towards the screen
    ball_handler_speed = rng.uniform(3.0, 7.0)
    # Screener: moves to set screen then rolls/pops
    screener_speed = rng.uniform(2.0, 5.0)
    dt = 1.0 / 25.0
    screen_set = False
    roll_start = rng.integers(T//4, 3*T//4)  # when to set screen
    for t in range(T):
        if t < roll_start:
            # Approach phase: ball-handler and screener move together
            dx = ball_handler_speed * dt * side
            x_start += dx
            # Screener stays with ball-handler
        else:
            # After screen: ball-handler continues, screener rolls or pops
            dx_ball = ball_handler_speed * dt * side
            x_start += dx_ball
            # Screener: roll towards basket (if side==1, basket at x=94; if side==-1, basket at x=0)
            basket_x = 94 if side == 1 else 0
            dx_screener = (basket_x - trajectory[t-1, 1, 0]) * 0.1 * dt * 25  # move 10% towards basket per second
            trajectory[t, 1, 0] += dx_screener
            # Keep screener y near the screen position
            trajectory[t, 1, 1] = y_start + rng.normal(0, 0.5)
        # Update ball-handler position
        trajectory[t, 0, 0] = x_start
        trajectory[t, 0, 1] = y_start + rng.normal(0, 0.5)  # slight y variation
        # Ball is with ball-handler
        trajectory[t, 10] = trajectory[t, 0]
        # Other players: spread out
        for i in range(2, 6):
            if t == 0:
                offset_x = rng.uniform(5, 15) * side
                offset_y = rng.uniform(-10, 10)
                trajectory[t, i] = [x_start + offset_x, y_start + offset_y]
            else:
                trajectory[t, i] = trajectory[t-1, i]
        for i in range(6, 10):
            if t == 0:
                offset_x = rng.uniform(5, 15) * side
                offset_y = rng.uniform(-10, 10)
                trajectory[t, i] = [x_start + offset_x, y_start + offset_y]
            else:
                trajectory[t, i] = trajectory[t-1, i]
    meta = {
        'ball_handler_idx': 0,
        'screener_idx': 1,
        'attack_direction': side
    }
    return trajectory, meta


def _generate_fast_break(rng: np.random.Generator, T: int) -> Tuple[np.ndarray, Dict]:
    """
    Generate fast break possession.
    Ball and a few players run quickly towards the opponent's basket.
    """
    trajectory = np.zeros((T, 11, 2))
    side = rng.choice([-1, 1])  # direction of attack
    # Start near own basket
    if side == 1:
        x_start = 5  # near own basket at x=0
        basket_x = 94
    else:
        x_start = 89  # near own basket at x=94
        basket_x = 0
    y_start = rng.uniform(20, 30)
    # Ball-handler (index 0) leads the break
    ball_handler_speed = rng.uniform(15.0, 25.0)
    # One or two other players (indices 1,2) trail
    other_speed = rng.uniform(10.0, 15.0)
    dt = 1.0 / 25.0
    for t in range(T):
        dx_ball = ball_handler_speed * dt * side
        x_start += dx_ball
        # Keep within court
        x_start = np.clip(x_start, 0, 94)
        trajectory[t, 0] = [x_start, y_start + rng.normal(0, 0.5)]  # ball-handler
        trajectory[t, 10] = trajectory[t, 0]  # ball
        # Trailing players: indices 1 and 2
        for i in [1, 2]:
            if t == 0:
                trail_x = x_start - rng.uniform(2, 5) * side
                trail_y = y_start + rng.uniform(-5, 5)
                trajectory[t, i] = [trail_x, trail_y]
            else:
                # Move towards ball-handler with some lag
                dx = other_speed * dt * side
                trajectory[t, i, 0] += dx
                trajectory[t, i, 1] = y_start + rng.normal(0, 0.5)
        # Other players (indices 3-9) stay back or move slowly
        for i in range(3, 10):
            if t == 0:
                offset_x = rng.uniform(-10, 10) * side
                offset_y = rng.uniform(-10, 10)
                trajectory[t, i] = [x_start + offset_x, y_start + offset_y]
            else:
                trajectory[t, i] = trajectory[t-1, i]  # stand still
    meta = {
        'ball_handler_idx': 0,
        'screener_idx': None,  # no screener in fast break
        'attack_direction': side
    }
    return trajectory, meta


def _generate_motion_offense(rng: np.random.Generator, T: int) -> Tuple[np.ndarray, Dict]:
    """
    Generate motion offense possession.
    Multiple players move, ball changes hands frequently.
    """
    trajectory = np.zeros((T, 11, 2))
    side = rng.choice([-1, 1])
    # Start with ball-handler at top of key
    if side == 1:
        x_start = 22  # near left side of court
    else:
        x_start = 72  # near right side of court
    y_start = rng.uniform(20, 30)
    # We'll simulate simple passes and cuts
    dt = 1.0 / 25.0
    # Assign ball-handler index that can change
    ball_handler_idx = 0
    # For simplicity, we'll have a few cutters
    cutter_indices = [1, 2, 3]
    # Set initial positions for players
    for i in range(11):
        if i == 0:
            trajectory[0, i] = [x_start, y_start]
        elif i in cutter_indices:
            # Cutters start near ball-handler
            offset_x = rng.uniform(-2, 2) * side
            offset_y = rng.uniform(-2, 2)
            trajectory[0, i] = [x_start + offset_x, y_start + offset_y]
        else:
            # Other players spread out
            offset_x = rng.uniform(10, 20) * side
            offset_y = rng.uniform(-15, 15)
            trajectory[0, i] = [x_start + offset_x, y_start + offset_y]
    # We'll simulate a few passes and cuts over time
    # This is a simplified model; for synthetic data we just need some motion
    for t in range(T):
        # Ball-handler moves slightly
        dx = rng.normal(0, 1.0) * dt * 25  # 1 ft/s random walk
        dy = rng.normal(0, 1.0) * dt * 25
        x_start += dx * side
        y_start += dy
        x_start = np.clip(x_start, 0, 94)
        y_start = np.clip(y_start, 0, 50)
        trajectory[t, 0] = [x_start, y_start]  # current ball-handler
        trajectory[t, 10] = trajectory[t, 0]  # ball
        # Cutters make cuts
        for i in cutter_indices:
            if t % 20 == 0:  # every 0.8 seconds, change cutter target
                target_x = rng.uniform(10, 84) * side
                target_y = rng.uniform(10, 40)
                # Move towards target
                dx = (target_x - trajectory[t-1, i, 0]) * 0.1 * dt * 25
                dy = (target_y - trajectory[t-1, i, 1]) * 0.1 * dt * 25
                trajectory[t, i, 0] += dx
                trajectory[t, i, 1] += dy
            else:
                # Continue moving towards last target
                pass  # keep previous velocity (simplified)
        # Other players move slowly
        for i in range(4, 10):
            if i not in cutter_indices:
                dx = rng.normal(0, 0.5) * dt * 25
                dy = rng.normal(0, 0.5) * dt * 25
                trajectory[t, i, 0] += dx
                trajectory[t, i, 1] += dy
    meta = {
        'ball_handler_idx': 0,  # simplified; in reality it changes
        'screener_idx': None,
        'attack_direction': side
    }
    return trajectory, meta


def generate_possession(label: str, rng: np.random.Generator, game_id: str, possession_id: str) -> Possession:
    """
    Generate a single possession with the given label.
    Returns a Possession object.
    """
    config = load_synthetic_config()
    # Determine duration in seconds, then convert to frames
    duration_range = config['duration_range'][label]
    duration_sec = rng.uniform(duration_range[0], duration_range[1])
    # Original FPS is 25, but we may downsample later in dataset
    original_fps = config['original_fps']
    T = int(round(duration_sec * original_fps))
    if T < 1:
        T = 1

    # Generate trajectory and meta based on label
    if label == 'fast_break':
        trajectory, meta = _generate_fast_break(rng, T)
    elif label == 'pick_and_roll':
        trajectory, meta = _generate_pick_and_roll(rng, T)
    elif label == 'isolation':
        trajectory, meta = _generate_isolation(rng, T)
    elif label == 'motion_offense':
        trajectory, meta = _generate_motion_offense(rng, T)
    else:
        raise ValueError(f"Unknown label: {label}")

    # Add Gaussian noise to trajectory (in feet)
    noise_std = config.get('position_noise_std', 0.5)
    if noise_std > 0:
        noise = rng.normal(loc=0.0, scale=noise_std, size=trajectory.shape)
        trajectory = trajectory + noise

    # Determine label source and possibly mixed label
    mixed_prob = config.get('mixed_label_prob', 0.0)
    if rng.random() < mixed_prob:
        # Choose a mixed label from combinations
        combinations = config.get('mixed_label_combinations', [])
        if combinations:
            combo = rng.choice(combinations)
            # Randomly pick one of the two as the label (we already have label, but we override)
            label = rng.choice(combo)
            meta['mixed_label'] = True
            meta['original_label_combo'] = combo
        else:
            meta['mixed_label'] = False
    else:
        meta['mixed_label'] = False

    # Add meta information
    meta['ball_handler_idx'] = meta.get('ball_handler_idx', 0)
    meta['screener_idx'] = meta.get('screener_idx', None)
    meta['attack_direction'] = meta.get('attack_direction', 1)

    # Create context (random but valid)
    shot_clock = rng.uniform(0, 24)
    score_diff = rng.integers(-20, 20)
    quarter = rng.integers(1, 4)
    game_clock_sec = rng.uniform(0, 12*60)  # assuming 12 minute quarters
    context = Context(
        shot_clock=shot_clock,
        score_diff=score_diff,
        quarter=quarter,
        game_clock_sec=game_clock_sec
    )

    # Create possession object
    possession = Possession(
        possession_id=possession_id,
        game_id=game_id,
        trajectory=trajectory.astype(np.float32),
        label=label,
        label_source=LabelSource.synthetic,
        context=context,
        meta=meta
    )
    return possession


def generate_dataset(n_games: int, poss_per_game: int, seed: Optional[int] = None) -> List[Possession]:
    """
    Generate a synthetic dataset of possessions.
    Returns a list of Possession objects.
    """
    config = load_synthetic_config()
    class_dist = config['class_distribution']
    labels = list(class_dist.keys())
    probs = list(class_dist.values())

    if seed is not None:
        rng = np.random.default_rng(seed)
        # Create a SeedSequence to spawn independent streams for each game
        seed_seq = np.random.SeedSequence(seed)
        child_seeds = seed_seq.spawn(n_games)
    else:
        rng = np.random.default_rng()
        child_seeds = [None] * n_games

    possessions = []
    for game_idx in range(n_games):
        game_id = f"game_{game_idx:03d}"
        if child_seeds[game_idx] is not None:
            game_rng = np.random.default_rng(child_seeds[game_idx])
        else:
            game_rng = rng
        for poss_idx in range(poss_per_game):
            possession_id = f"{game_id}_poss_{poss_idx:03d}"
            # Choose label according to class distribution
            label = rng.choice(labels, p=probs)
            possession = generate_possession(label, game_rng, game_id, possession_id)
            possessions.append(possession)
    return possessions