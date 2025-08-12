
import json
import numpy as np
import pandas as pd
from dash import Dash, dcc, html, Input, Output, callback_context
import plotly.graph_objects as go
from twin.db import fetch_plate_times, fetch_plate_snapshot, fetch_well_series, upsert_state
from twin.predict import predict_next

PLATE_ID = "DEMO_PLATE_001"

app = Dash(__name__)
server = app.server

def plate_heatmap(df_snapshot: pd.DataFrame):
    # Convert well labels like "A1".."L8" to grid indices
    rows = list(range(1,9))   # 8 rows
    cols = list("ABCDEFGHJKL")  # 12 columns (skip I)
    well_to_rc = {f"{c}{r}": (rows.index(r), cols.index(c)) for r in rows for c in cols}

    z = np.full((8, 12), np.nan)
    text = np.full((8, 12), "", dtype=object)

    for _, r in df_snapshot.iterrows():
        rr, cc = well_to_rc[r["well"]]
        z[rr, cc] = r["distance"]
        text[rr, cc] = f"{r['well']}<br>{r['compound']} ({r['dose_uM']} uM)<br>dist={r['distance']:.2f}"

    fig = go.Figure(data=go.Heatmap(
        z=z, x=list(cols), y=list(rows), hoverinfo="text", text=text, colorbar_title="Distance"
    ))
    fig.update_yaxes(autorange="reversed", title_text="Row")  # A at left, 1 at top
    fig.update_xaxes(title_text="Column")
    fig.update_layout(margin=dict(l=40, r=40, t=40, b=40), height=500, clickmode="event+select")
    return fig

def layout():
    times = fetch_plate_times(PLATE_ID)
    if not times:
        times = [0]
    return html.Div([
        html.H2("Digital Twin — HCS Plate Twin (Demo)"),
        html.Div([
            html.Div([
                html.Label("Time (hours)"),
                dcc.Slider(min=min(times), max=max(times), value=times[0],
                           marks={t: str(int(t)) for t in times}, step=None, id="time-slider"),
                dcc.Graph(id="plate-graph")
            ], style={"width": "62%", "display": "inline-block", "verticalAlign": "top"}),
            html.Div([
                html.H4("Well details"),
                html.Div(id="well-meta"),
                dcc.Graph(id="well-series")
            ], style={"width": "36%", "display": "inline-block", "paddingLeft": "1%"})
        ])
    ], style={"padding": "12px"})

app.layout = layout()

@app.callback(
    Output("plate-graph", "figure"),
    Input("time-slider", "value")
)
def update_plate_graph(time_h):
    snap = fetch_plate_snapshot(PLATE_ID, float(time_h))
    df = pd.DataFrame(snap)
    return plate_heatmap(df.assign(time_h=time_h))

@app.callback(
    Output("well-series", "figure"),
    Output("well-meta", "children"),
    Input("plate-graph", "clickData"),
    Input("time-slider", "value")
)
def update_well(clickData, time_h):
    well = None
    if clickData and "points" in clickData:
        pt = clickData["points"][0]
        # Convert plot coordinates back to well (approximate via text parsing from hover)
        # We stored well name in hover text -> extract it
        hover = pt.get("text", "")
        if "<br>" in hover:
            well = hover.split("<br>")[0]
    if not well:
        return go.Figure(), "Click a well on the heatmap."

    series = fetch_well_series(PLATE_ID, well)
    if not series:
        return go.Figure(), f"{well}: no data"

    df = pd.DataFrame(series)
    # simple prediction: next-step forecast for each prefix
    preds = []
    for k in range(1, len(df)+1):
        preds.append(predict_next(df["distance"].values[:k]))
    df["pred_step"] = preds

    # Persist the latest prediction back into DB for the selected time point
    latest_time = float(df["time_h"].iloc[-1])
    latest_pred = float(df["pred_step"].iloc[-1]) if not np.isnan(df["pred_step"].iloc[-1]) else None
    # writeback for the latest snapshot only (optional)
    rows = [{
        "plate_id": PLATE_ID,
        "well": well,
        "time_h": latest_time,
        "compound": df["compound"].iloc[-1],
        "dose_uM": float(df["dose_uM"].iloc[-1]),
        "features": [],
        "distance": float(df["distance"].iloc[-1]),
        "pred_distance": latest_pred
    }]
    upsert_state(rows, "twin.db")

    fig = go.Figure()
    fig.add_scatter(x=df["time_h"], y=df["distance"], mode="lines+markers", name="distance")
    fig.add_scatter(x=df["time_h"], y=df["pred_step"], mode="lines", name="pred (next‑step)")
    fig.update_layout(height=350, margin=dict(l=40, r=40, t=10, b=40),
                      xaxis_title="Time (h)", yaxis_title="Phenotype distance")

    meta = f"""
    <b>Well:</b> {well}<br>
    <b>Compound:</b> {df['compound'].iloc[-1]}<br>
    <b>Dose (uM):</b> {df['dose_uM'].iloc[-1]}<br>
    <b>Current distance:</b> {df['distance'].iloc[-1]:.3f}<br>
    <b>Predicted next distance:</b> {latest_pred:.3f if latest_pred is not None else 'NA'}
    """
    return fig, meta

if __name__ == "__main__":
    print("Open the local URL shown by Dash to view the app.")
    app.run_server(debug=True)
