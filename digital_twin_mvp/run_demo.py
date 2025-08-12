
import time, json, sqlite3
import numpy as np
from twin.db import init_db, upsert_state
from twin.ingest import make_plate_layout, simulate_features, compute_distance, dmso_reference

PLATE_ID = "DEMO_PLATE_001"
TIMES = [0, 6, 12, 24, 36, 48]  # hours
DIM = 256

def main():
    print("Initializing DB...")
    init_db("twin.db")
    layout = make_plate_layout()
    print(f"Simulating plate {PLATE_ID} with {len(layout)} wells...")

    for t in TIMES:
        dmso_ref = dmso_reference(layout, t, dim=DIM)
        rows = []
        for well, (cmpd, dose) in layout.items():
            feat = simulate_features(cmpd, dose, t, dim=DIM, seed=hash(well) % (10**6))
            dist = compute_distance(feat, dmso_ref)
            row = {
                "plate_id": PLATE_ID,
                "well": well,
                "time_h": float(t),
                "compound": cmpd,
                "dose_uM": float(dose),
                "features": feat.tolist(),
                "distance": float(dist),
                "pred_distance": None  # will be filled by app or a scheduler
            }
            rows.append(row)
        upsert_state(rows, "twin.db")
        print(f"Inserted snapshot at T={t}h with {len(rows)} rows.")
    print("Done. You can now run:  python app.py")

if __name__ == "__main__":
    main()
