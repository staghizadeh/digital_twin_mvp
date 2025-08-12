
import numpy as np
from typing import Dict, List, Tuple

WELLS_96 = [f"{c}{r}" for r in range(1,9) for c in "ABCDEFGHJKL"]  # 12x8, skipping I to mimic plate labels

def make_plate_layout() -> Dict[str, Tuple[str, float]]:
    """Assign compound name and dose to each well; some DMSO controls included."""
    layout = {}
    rng = np.random.default_rng(42)
    compounds = [f"CMPD_{i:03d}" for i in range(1,80)]
    doses = np.array([0.03, 0.1, 0.3, 1, 3, 10])
    dmso_wells = set(rng.choice(WELLS_96, size=10, replace=False))
    for w in WELLS_96:
        if w in dmso_wells:
            layout[w] = ("DMSO", 0.0)
        else:
            layout[w] = (rng.choice(compounds), float(rng.choice(doses)))
    return layout

def simulate_features(compound: str, dose: float, time_h: float, dim: int = 256, seed: int = 0):
    """Simulate a feature vector; active compounds drift away from baseline over time & dose."""
    rng = np.random.default_rng(seed + int(time_h*7))
    base = rng.normal(0, 1, dim)
    # drift magnitude increases with log(dose+1) and time; DMSO stays near 0
    if compound != "DMSO":
        drift = np.log10(dose + 1.1) * (1 + time_h/48.0) * rng.normal(0, 0.6, dim)
        feat = base + drift
    else:
        feat = base * 0.2  # near baseline
    return feat.astype(np.float32)

def compute_distance(feat: np.ndarray, dmso_feat_mean: np.ndarray) -> float:
    return float(np.linalg.norm(feat - dmso_feat_mean))

def dmso_reference(layout, time_h, dim=256) -> np.ndarray:
    feats = []
    for w, (cmpd, dose) in layout.items():
        if cmpd == "DMSO":
            feats.append(simulate_features(cmpd, dose, time_h, dim=dim, seed=hash(w) % (10**6)))
    return np.mean(np.stack(feats), axis=0) if feats else np.zeros(dim, dtype=np.float32)
