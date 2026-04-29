import numpy as np
print("=" * 40)
print("DAY 1 — NumPy Practice")
print("=" * 40)

# --- Student scores dataset ---
scores=np.array([72, 85, 90, 61, 78, 95, 55, 88, 74, 92])
print(f"\nScores: {scores}")
print(f"Shape: {scores.shape}")
print(f"Mean: {scores.mean():.2f}")
print(f"Highest: {scores.max()}")
print(f"Lowest: {scores.min()}")
print(f"Std Dev: {scores.std():.2f}")


# --- Normalize scores to 0-1 range ---
# This is exactly what ML does to features before training!
min_score = scores.min()
max_score = scores.max()
normalized_score=(scores - min_score) / (max_score - min_score)
print(f"\nNormalized scores: {normalized_score.round(2)}")


# --- Filter students who passed (>= 70) ---
passed=scores[scores>=70]
failed=scores[scores<70]
print(f"\nPassed ({len(passed)} students): {passed}")
print(f"Failed ({len(failed)} students): {failed}")