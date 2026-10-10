"""
Sanity check for synthetic data: train logistic regression on simple features.
Features: average speed (ball), min distance ball-handler-screener (or large if no screener), trajectory length.
Report accuracy and confusion matrix.
SYNTHETIC - not for reporting
"""
import pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
import os

def compute_features(possession):
    """Compute the three features for a possession."""
    traj = possession.trajectory  # [T, 11, 2] in feet
    T = traj.shape[0]
    # 1. Average speed of ball (entity index 10) over time
    # speed per frame: distance moved per frame divided by time per frame (1/25 sec)
    # We'll compute displacement between consecutive frames for the ball
    ball_traj = traj[:, 10, :]  # [T, 2]
    if T > 1:
        displacements = np.linalg.norm(np.diff(ball_traj, axis=0), axis=1)  # [T-1]
        avg_speed = np.mean(displacements) / (1.0/25.0)  # ft/sec
    else:
        avg_speed = 0.0
    # 2. Minimum distance between ball-handler (0) and screener (1) if screener exists
    screener_idx = possession.meta.get('screener_idx', None)
    if screener_idx is not None:
        # screener_idx should be 1 according to our generation, but we use meta
        bh_traj = traj[:, 0, :]  # [T, 2]
        sc_traj = traj[:, screener_idx, :]  # [T, 2]
        distances = np.linalg.norm(bh_traj - sc_traj, axis=1)  # [T]
        min_dist = np.min(distances)
    else:
        # No screener: set to a large value (court diagonal)
        court_length = 94.0
        court_width = 50.0
        min_dist = np.sqrt(court_length**2 + court_width**2)  # approx 106.0 ft
    # 3. Trajectory length (number of frames)
    length = T
    return np.array([avg_speed, min_dist, length], dtype=np.float32)

def main():
    # Load synthetic data
    data_path = os.path.join("data", "synthetic", "possessions.pkl")
    if not os.path.exists(data_path):
        print(f"Data file not found: {data_path}. Please run make_synthetic.py first.")
        return
    with open(data_path, 'rb') as f:
        possessions = pickle.load(f)
    print(f"Loaded {len(possessions)} possessions.")
    # Extract features and labels
    features = []
    labels = []
    label_to_idx = {"pick_and_roll": 0, "isolation": 1, "motion_offense": 2, "fast_break": 3}
    for p in possessions:
        features.append(compute_features(p))
        labels.append(label_to_idx[p.label])
    features = np.stack(features, axis=0)  # [N, 3]
    labels = np.array(labels, dtype=np.int64)
    # Standardize features
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    # Train logistic regression (we'll use the whole data for simplicity, as it's a sanity check)
    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(features_scaled, labels)
    # Predict on the same data (to see if features are predictive)
    pred = clf.predict(features_scaled)
    acc = accuracy_score(labels, pred)
    print(f"\nAccuracy on training data: {acc:.4f}")
    # Confusion matrix
    cm = confusion_matrix(labels, pred)
    print("\nConfusion matrix (rows: true, cols: pred):")
    print(cm)
    # Print class names for clarity
    class_names = list(label_to_idx.keys())
    print("Class names:", class_names)
    # Also report feature importance (coefficients) for inspection
    print("\nFeature coefficients (per class, after scaling):")
    for i, class_name in enumerate(class_names):
        print(f"  {class_name}: {clf.coef_[i]}")
    print(f"Intercept: {clf.intercept_}")
    # If accuracy is too high or too low, give a hint
    if acc > 0.95:
        print("\nNote: Accuracy is very high (>95%), suggesting the synthetic data may be too easy.")
    elif acc < 0.4:
        print("\nNote: Accuracy is low (<40%), suggesting the synthetic data may be too hard or features not informative.")
    else:
        print("\nNote: Accuracy is in a reasonable range for a sanity check.")

if __name__ == "__main__":
    main()