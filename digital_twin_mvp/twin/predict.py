
import numpy as np

class EWMATrend:
    """Simple exponential smoothing + last-step trend to predict next distance."""
    def __init__(self, alpha: float = 0.4):
        self.alpha = alpha
        self.s = None  # smoothed value
        self.last = None

    def update(self, x: float) -> float:
        if self.s is None:
            self.s = x
            self.last = x
            return x
        new_s = self.alpha * x + (1 - self.alpha) * self.s
        trend = new_s - self.s
        self.s = new_s
        self.last = x
        return float(self.s + trend)

def predict_next(distances):
    """Return next-step prediction for a time series of distances."""
    model = EWMATrend(alpha=0.45)
    pred = None
    for d in distances:
        pred = model.update(float(d))
    return float(pred) if pred is not None else None
