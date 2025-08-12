# Digital Twin MVP (Biology HCS)

This is a **minimal Python implementation** of a digital twin tailored for **high-throughput microscopy in drug discovery**.  
It includes:
- A **stream simulator** that generates well-level feature vectors across time
- A **SQLite-backed twin state** (current + historical)
- A **simple prediction module** for phenotypic shift
- A **Dash app** to explore plates over time and inspect predictions

## Quickstart
1) Install deps (ideally in a fresh venv):
```
pip install -r requirements.txt
```
2) Initialize DB and start the stream (creates a demo plate with simulated data):
```
python run_demo.py
```
3) Launch the dashboard:
```
python app.py
```
Then open the printed local URL in your browser.

## What it does
- Simulates a 96‑well plate (12x8) with **compounds, doses, and timepoints**
- Generates **feature vectors** per well and **computes distances** from a DMSO baseline
- Stores states in a **SQLite** database (`twin.db`)
- Provides **near‑term predictions** via a simple trend model
- Dash UI shows a **plate heatmap** and **well time‑series** (actual vs predicted)

## Where to extend
- Replace the simulator with your **real feature extractor** (ResNet, CellProfiler, etc.)
- Swap the simple predictor with **RNN/temporal models** or **Gaussian Processes**
- Add **UMAP/PCA** embeddings and similarity search to rank compounds
- Push states to **Postgres** and add a **FastAPI** service for multi-user scale
