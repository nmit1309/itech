"""
Generate synthetic possession data for SmartCoach AI.
SYNTHETIC - not for reporting
"""

import os
import pickle
import numpy as np
from smartcoach.data.synthetic import generate_dataset
from smartcoach.data.dataset import PossessionDataset
from smartcoach.schema import LabelSource
import yaml
from pathlib import Path


def main():
    # Load synthetic data configuration
    config_path = "configs/synthetic.yaml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Get parameters from config with defaults
    n_games = config.get('n_games', 30)
    poss_per_game = config.get('poss_per_game', 50)
    seed = config.get('seed', 42)

    print(f"Generating synthetic data: {n_games} games, {poss_per_game} possessions per game, seed={seed}")

    # Generate dataset
    possessions = generate_dataset(n_games=n_games, poss_per_game=poss_per_game, seed=seed)

    # Print class distribution
    labels = [p.label for p in possessions if p.label is not None]
    unique, counts = np.unique(labels, return_counts=True)
    print("\nClass distribution:")
    for label, count in zip(unique, counts):
        print(f"  {label}: {count} ({count/len(labels)*100:.1f}%)")

    # Print possession length statistics
    lengths = [len(p.trajectory) for p in possessions]
    print(f"\nPossession length (frames):")
    print(f"  Min: {np.min(lengths)}, Max: {np.max(lengths)}, Mean: {np.mean(lengths):.1f}, Std: {np.std(lengths):.1f}")

    # Save to file
    output_dir = Path("data/synthetic")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "possessions.pkl"
    with open(output_path, 'wb') as f:
        pickle.dump(possessions, f)
    print(f"\nSaved {len(possessions)} possessions to {output_path}")

    # Optional: quick sanity check using PossessionDataset
    print("\n--- Sanity check with PossessionDataset ---")
    dataset = PossessionDataset(possessions, flip_court_flag=True, normalize_mode="-1_1")
    # Check a few samples
    for i in range(min(3, len(dataset))):
        traj, label, length, mask, context = dataset[i]
        print(f"Sample {i}: trajectory shape {traj.shape}, label {label}, length {length}")
        print(f"  Context: {context}")
        # Check that trajectory is normalized to [-1, 1]
        assert traj.min() >= -1.0 and traj.max() <= 1.0, "Trajectory not in [-1, 1]"
        # Check that mask is all True for valid length
        assert mask[:length].all(), "Mask false in valid region"
        assert not mask[length:].any(), "Mask true in padding region"
    print("Sanity check passed.")


if __name__ == "__main__":
    main()