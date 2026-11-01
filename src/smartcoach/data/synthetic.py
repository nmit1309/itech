"""SYNTHETIC - not for reporting
Synthetic possession data generation for SmartCoach AI.

Entity convention: 0 = ball-handler, 1 = screener, 2-4 = other offense,
5-9 = defense, 10 = ball. Possessions are built attacking towards increasing x,
then mirrored when attack_direction is -1.
"""

import numpy as np
from pathlib import Path
from typing import Tuple, Optional, Dict, List
from smartcoach.config import load_config
from smartcoach.schema import Possession, LabelSource, Context

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "synthetic.yaml"
BALL = 10
OFFENSE = range(5)
BASKET_OFFSET_FT = 5.25  # distance from the baseline to the rim


def load_synthetic_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict:
    """Load synthetic data generation configuration."""
    return load_config(config_path)


def _uniform(rng: np.random.Generator, bounds: List[float]) -> float:
    return float(rng.uniform(bounds[0], bounds[1]))


def _basket(config: dict) -> np.ndarray:
    return np.array([config['court_length_ft'] - BASKET_OFFSET_FT, config['court_width_ft'] / 2])


def _walk(rng: np.random.Generator, start: np.ndarray, T: int, speed: float, dt: float) -> np.ndarray:
    """Random walk around a start point, returns [T, 2]."""
    steps = rng.normal(0.0, speed * dt, size=(T, 2))
    steps[0] = 0.0
    return start + np.cumsum(steps, axis=0)


def _path(start: np.ndarray, targets: List[np.ndarray], T: int, speed: float, dt: float) -> np.ndarray:
    """Move through targets at constant speed, then stay at the last one. Returns [T, 2]."""
    positions = np.zeros((T, 2))
    position = np.asarray(start, dtype=float)
    remaining = list(targets)
    for t in range(T):
        positions[t] = position
        budget = speed * dt
        while remaining and budget > 0:
            delta = remaining[0] - position
            distance = np.linalg.norm(delta)
            if distance <= budget:
                position = remaining.pop(0)
                budget -= distance
            else:
                position = position + delta / distance * budget
                budget = 0.0
    return positions


def _offense_spots(rng: np.random.Generator, config: dict) -> np.ndarray:
    """Half-court starting spots for the 5 offensive players, returns [5, 2]."""
    length, width = config['court_length_ft'], config['court_width_ft']
    spots = np.array([
        [length - 30, width / 2],
        [length - 18, width / 2],
        [length - 25, 7],
        [length - 25, width - 7],
        [length - 7, 4],
    ], dtype=float)
    return spots + rng.uniform(-3, 3, size=spots.shape)


def _court_point(rng: np.random.Generator, config: dict) -> np.ndarray:
    """Random point in the attacking half-court."""
    length, width = config['court_length_ft'], config['court_width_ft']
    return np.array([rng.uniform(length - 32, length - 3), rng.uniform(3, width - 3)])


def _add_idle(rng: np.random.Generator, trajectory: np.ndarray, spots: np.ndarray, indices: List[int],
              dt: float, config: dict) -> None:
    """Fill slowly moving offensive players."""
    for i in indices:
        speed = _uniform(rng, config['speed']['other_players'])
        trajectory[:, i] = _walk(rng, spots[i], trajectory.shape[0], speed, dt)


def _add_defense(rng: np.random.Generator, trajectory: np.ndarray, dt: float, config: dict) -> None:
    """Each defender shadows one attacker from the basket side."""
    T = trajectory.shape[0]
    basket = _basket(config)
    for i in OFFENSE:
        gap = rng.uniform(0.1, 0.3)
        drift = _walk(rng, np.zeros(2), T, _uniform(rng, config['speed']['other_players']), dt)
        trajectory[:, 5 + i] = trajectory[:, i] + (basket - trajectory[:, i]) * gap + drift


def _generate_isolation(rng: np.random.Generator, T: int, dt: float, config: dict) -> Tuple[np.ndarray, Dict]:
    """Ball-handler works one side alone while teammates stay spaced on the weak side."""
    trajectory = np.zeros((T, 11, 2))
    spots = _offense_spots(rng, config)
    length, width = config['court_length_ft'], config['court_width_ft']
    side_y = rng.choice([8.0, width - 8.0])
    start = np.array([rng.uniform(length - 30, length - 20), side_y])
    speed = _uniform(rng, config['speed']['isolation_ball_handler'])
    n_moves = int(rng.integers(1, 4))
    moves = [start + rng.uniform(-8, 8, size=2) for _ in range(n_moves)]
    trajectory[:, 0] = _path(start, moves + [_basket(config)], T, speed, dt)
    # Teammates clear out to the far side of the court
    spots[1:, 1] = width - side_y + rng.uniform(-6, 6, size=4) * np.sign(width / 2 - side_y)
    _add_idle(rng, trajectory, spots, [1, 2, 3, 4], dt, config)
    trajectory[:, BALL] = trajectory[:, 0]
    _add_defense(rng, trajectory, dt, config)
    return trajectory, {'ball_handler_idx': 0, 'screener_idx': None}


def _generate_pick_and_roll(rng: np.random.Generator, T: int, dt: float, config: dict) -> Tuple[np.ndarray, Dict]:
    """Screener meets the ball-handler, then rolls to the basket while the handler drives."""
    trajectory = np.zeros((T, 11, 2))
    spots = _offense_spots(rng, config)
    basket = _basket(config)
    screen_t = int(rng.integers(T // 4, 3 * T // 4))
    handler_speed = _uniform(rng, config['speed']['pick_and_roll_ball_handler'])
    screener_speed = _uniform(rng, config['speed']['pick_and_roll_screener'])
    screen_point = spots[0] + np.array([rng.uniform(2, 6), rng.uniform(-4, 4)])

    handler = _path(spots[0], [screen_point], screen_t, handler_speed * 0.5, dt)
    handler_after = _path(handler[-1], [basket + rng.uniform(-4, 4, size=2)], T - screen_t, handler_speed, dt)
    trajectory[:, 0] = np.concatenate([handler, handler_after])

    screener = _path(spots[1], [screen_point], screen_t, screener_speed, dt)
    screener_after = _path(screener[-1], [basket + rng.uniform(-5, 5, size=2)], T - screen_t, screener_speed, dt)
    trajectory[:, 1] = np.concatenate([screener, screener_after])

    _add_idle(rng, trajectory, spots, [2, 3, 4], dt, config)
    trajectory[:, BALL] = trajectory[:, 0]
    _add_defense(rng, trajectory, dt, config)
    return trajectory, {'ball_handler_idx': 0, 'screener_idx': 1}


def _generate_fast_break(rng: np.random.Generator, T: int, dt: float, config: dict) -> Tuple[np.ndarray, Dict]:
    """Ball-handler and runners push from the backcourt towards the basket."""
    trajectory = np.zeros((T, 11, 2))
    length, width = config['court_length_ft'], config['court_width_ft']
    basket = _basket(config)
    start_x = length * rng.uniform(*config['fast_break_start_frac'])
    handler_speed = _uniform(rng, config['speed']['fast_break_ball_handler'])
    start = np.array([start_x, rng.uniform(15, width - 15)])
    trajectory[:, 0] = _path(start, [basket + rng.uniform(-3, 3, size=2)], T, handler_speed, dt)
    for i in range(1, 5):
        speed = _uniform(rng, config['speed']['fast_break_runner'])
        behind = np.array([start_x - rng.uniform(0, 12), rng.uniform(5, width - 5)])
        target = np.array([length - rng.uniform(8, 28), rng.uniform(5, width - 5)])
        trajectory[:, i] = _path(behind, [target], T, speed, dt)
    trajectory[:, BALL] = trajectory[:, 0]
    _add_defense(rng, trajectory, dt, config)
    return trajectory, {'ball_handler_idx': 0, 'screener_idx': None}


def _generate_motion_offense(rng: np.random.Generator, T: int, dt: float, config: dict) -> Tuple[np.ndarray, Dict]:
    """Players keep cutting and the ball changes hands several times."""
    trajectory = np.zeros((T, 11, 2))
    spots = _offense_spots(rng, config)
    for i in OFFENSE:
        speed = _uniform(rng, config['speed']['motion_cutter'])
        targets = [_court_point(rng, config) for _ in range(8)]
        trajectory[:, i] = _path(spots[i], targets, T, speed, dt)

    # Ball follows the current holder, with a short interpolated flight on each pass
    pass_frames = int(config['motion_pass_frames'])
    holder = 0
    t = 0
    while t < T:
        hold = int(rng.integers(*config['motion_hold_frames']))
        end = min(t + hold, T)
        trajectory[t:end, BALL] = trajectory[t:end, holder]
        t = end
        if t >= T:
            break
        receiver = int(rng.choice([i for i in OFFENSE if i != holder]))
        end = min(t + pass_frames, T)
        for k, frame in enumerate(range(t, end), start=1):
            weight = k / (pass_frames + 1)
            trajectory[frame, BALL] = (1 - weight) * trajectory[frame, holder] + weight * trajectory[frame, receiver]
        holder = receiver
        t = end

    _add_defense(rng, trajectory, dt, config)
    return trajectory, {'ball_handler_idx': 0, 'screener_idx': None}


_GENERATORS = {
    'fast_break': _generate_fast_break,
    'pick_and_roll': _generate_pick_and_roll,
    'isolation': _generate_isolation,
    'motion_offense': _generate_motion_offense,
}


def generate_possession(label: str, rng: np.random.Generator, game_id: str, possession_id: str,
                        config: Optional[dict] = None) -> Possession:
    """
    Generate a single possession with the given label.
    Returns a Possession object.
    """
    if label not in _GENERATORS:
        raise ValueError(f"Unknown label: {label}")
    if config is None:
        config = load_synthetic_config()

    # Possessions are generated directly at the downsampled frame rate
    target_fps = config['target_fps']
    dt = 1.0 / target_fps
    duration_sec = _uniform(rng, config['duration_range'][label])
    T = max(2, int(round(duration_sec * target_fps)))

    trajectory, meta = _GENERATORS[label](rng, T, dt, config)

    # Hybrid possession: the label stays dominant, a second tactic is blended in
    meta['mixed_with'] = None
    partners = [
        other for pair in config.get('mixed_label_combinations', []) if label in pair
        for other in pair if other != label
    ]
    if partners and rng.random() < config.get('mixed_label_prob', 0.0):
        partner = str(rng.choice(partners))
        other_trajectory, _ = _GENERATORS[partner](rng, T, dt, config)
        weight = _uniform(rng, config['mixed_blend_range'])
        trajectory = (1 - weight) * trajectory + weight * other_trajectory
        meta['mixed_with'] = partner

    # Keep true positions on the court; only measurement noise may step outside
    trajectory[:, :, 0] = np.clip(trajectory[:, :, 0], 0, config['court_length_ft'])
    trajectory[:, :, 1] = np.clip(trajectory[:, :, 1], 0, config['court_width_ft'])

    # Add Gaussian noise to trajectory (in feet)
    noise_std = config.get('position_noise_std', 0.5)
    if noise_std > 0:
        trajectory = trajectory + rng.normal(loc=0.0, scale=noise_std, size=trajectory.shape)

    # Mirror half of the possessions so both attack directions exist
    attack_direction = int(rng.choice([-1, 1]))
    if attack_direction == -1:
        trajectory[:, :, 0] = config['court_length_ft'] - trajectory[:, :, 0]
    meta['attack_direction'] = attack_direction

    # Create context (random but valid)
    context = Context(
        shot_clock=rng.uniform(0, 24),
        score_diff=int(rng.integers(-20, 20, endpoint=True)),
        quarter=int(rng.integers(1, 4, endpoint=True)),
        game_clock_sec=rng.uniform(0, 12 * 60),  # assuming 12 minute quarters
    )

    # Create possession object
    return Possession(
        possession_id=possession_id,
        game_id=game_id,
        trajectory=trajectory.astype(np.float32),
        label=label,
        label_source=LabelSource.synthetic,
        context=context,
        meta=meta
    )


def generate_dataset(n_games: int, poss_per_game: int, seed: Optional[int] = None,
                     config: Optional[dict] = None) -> List[Possession]:
    """
    Generate a synthetic dataset of possessions.
    Each game has its own random stream, so adding games never changes earlier games.
    Returns a list of Possession objects.
    """
    if config is None:
        config = load_synthetic_config()
    class_dist = config['class_distribution']
    labels = list(class_dist.keys())
    probs = list(class_dist.values())

    possessions = []
    for game_idx, child_seed in enumerate(np.random.SeedSequence(seed).spawn(n_games)):
        game_id = f"game_{game_idx:03d}"
        game_rng = np.random.default_rng(child_seed)
        for poss_idx in range(poss_per_game):
            possession_id = f"{game_id}_poss_{poss_idx:03d}"
            # Choose label according to class distribution
            label = str(game_rng.choice(labels, p=probs))
            possessions.append(generate_possession(label, game_rng, game_id, possession_id, config))
    return possessions
