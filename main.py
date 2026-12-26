import numpy as np
import plotly.express as px
import yfinance as yf
import plotly.graph_objects as go

from pathlib import Path

FIGURES_DIR = Path(__file__).resolve().parent / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

print("Saving figures to:", FIGURES_DIR)

tickers = ["NVDA", "SPY"]
df = yf.download(
    tickers,
    start="2021-12-26",
    end="2026-12-26",
    auto_adjust=True
)
df_cierre = df["Close"]
retornos = df_cierre.pct_change().dropna()

x = retornos["SPY"].to_numpy()
y = retornos["NVDA"].to_numpy()


fig = px.scatter(
    x=x,
    y=y,
    labels={"x": "SPY Daily Returns", "y": "NVDA Daily Returns"},
    title="NVDA vs SPY; Daily Returns (5 Years)"
)
fig.write_html(FIGURES_DIR / "scatter.html")
fig.show()

def compute_cost(x, y, w, b):
    predictions = x*w + b
    errors = predictions - y
    squared_errors = errors ** 2 
    m = len(x)
    cost = np.sum(squared_errors) / (2 * m)
    return cost

def compute_gradient(x, y, w, b):
    predictions = x*w + b
    errors = predictions - y
    m = len(x)
    dj_dw = errors*x
    dj_db = errors
    dw = np.sum(dj_dw) / m
    db = np.sum(dj_db) / m
    return dw, db

def gradient_descent(x, y, w, b, learning_rate, num_iters):
    cost_history = []
    w_history = [w]
    b_history = [b]
    for i in range(num_iters):
        dw, db = compute_gradient(x, y, w, b)
        w = w - learning_rate*dw
        b = b - learning_rate*db
        cost = compute_cost(x, y, w, b)
        cost_history.append(cost)
        w_history.append(w)
        b_history.append(b)
    return w, b, cost_history, w_history, b_history

w_final, b_final, history, w_history, b_history = gradient_descent(x, y, 0, 0, 1.0, 100000)

print("\n--- Gradient Descent Results ---")
print(f"Beta: {w_final:.8f}")
print(f"Alpha: {b_final:.8f}")
print(f"Initial Cost: {compute_cost(x, y, 0, 0):.12f}")
print(f"Final Cost: {history[-1]:.12f}")

dw_final, db_final = compute_gradient(x, y, w_final, b_final)

print(f"Gradient Norm: {np.linalg.norm([dw_final, db_final]):.4e}")

fig = px.line(
    x=range(1, len(history) + 1),
    y=history,
    title="Gradient Descent; Cost Convergence",
    labels={"x": "Iteration", "y": "Cost J(w,b)"}
)
fig.write_html(FIGURES_DIR / "convergence.html")
fig.show()

x_line = np.linspace(x.min(), x.max(), 200)
y_line = w_final * x_line + b_final

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=x,
    y=y,
    mode="markers",
    name="Observed returns",
    marker=dict(color="royalblue", opacity=0.4)
))

fig.add_trace(go.Scatter(
    x=x_line,
    y=y_line,
    mode="lines",
    name="Estimated regression",
    line=dict(color="red", width=3)
))

fig.update_layout(
    title=f"NVDA vs SPY; Beta: {w_final:.4f}",
    xaxis_title="SPY Daily Returns",
    yaxis_title="NVDA Daily Returns",
    template="plotly_dark"
)

fig.update_xaxes(tickformat=".1%")
fig.update_yaxes(tickformat=".1%")

fig.write_html(FIGURES_DIR / "regression.html")
fig.show()

w_values = np.linspace(-2, 6, 100)
b_values = np.linspace(-0.04, 0.04, 100)

W, B = np.meshgrid(w_values, b_values)

Z = np.zeros_like(W)

for i in range(W.shape[0]):
    for j in range(W.shape[1]):
        Z[i, j] = compute_cost(
            x, y, W[i, j], B[i, j]
        )

fig = go.Figure()

fig.add_trace(go.Surface(
    x=W,
    y=B,
    z=Z,
    colorscale="Viridis",
    opacity=0.85,
    name="Cost surface"
))

fig.add_trace(go.Scatter3d(
    x=[w_final],
    y=[b_final],
    z=[compute_cost(x, y, w_final, b_final)],
    mode="markers",
    marker=dict(size=7, color="red"),
    name="Estimated minimum"
))

fig.update_layout(
    title="Cost Function;3D Optimization Landscape",
    template="plotly_dark",
    scene=dict(
        xaxis_title="Beta (w)",
        yaxis_title="Alpha (b)",
        zaxis_title="Cost J(w,b)"
    )
)

fig.write_html(FIGURES_DIR / "cost_surface.html")
fig.show()

fig = go.Figure()

fig.add_trace(go.Contour(
    x=w_values,
    y=b_values,
    z=Z,
    colorscale="Viridis",
    contours=dict(showlabels=True),
    ncontours=35
))

fig.add_trace(go.Scatter(
    x=w_history[::100],
    y=b_history[::100],
    mode="lines",
    line=dict(color="red", width=3),
    name="Gradient Descent Trajectory"
))

fig.add_trace(go.Scatter(
    x=[w_history[0]],
    y=[b_history[0]],
    mode="markers",
    marker=dict(color="white", size=10),
    name="Starting Point"
))

fig.add_trace(go.Scatter(
    x=[w_final],
    y=[b_final],
    mode="markers",
    marker=dict(color="red", size=12, symbol="star"),
    name="Global Minimum Estimate"
))

fig.update_layout(
    title="Gradient Descent; Optimization Trajectory",
    xaxis_title="Beta (w)",
    yaxis_title="Alpha (b)",
    template="plotly_dark"
)

fig.write_html(FIGURES_DIR / "optimization_trajectory.html")
fig.show()


def compute_ols(x, y):
    x_mean = np.mean(x)
    y_mean = np.mean(y)

    w = np.sum((x - x_mean) * (y - y_mean)) / np.sum((x - x_mean)**2)
    b = y_mean - w * x_mean

    return w, b


w_ols, b_ols = compute_ols(x, y)

print("\n--- OLS vs Gradient Descent ---")

print(f"Beta GD:       {w_final:.12f}")
print(f"Beta OLS:      {w_ols:.12f}")
print(f"Difference:    {abs(w_final - w_ols):.12f}")

print(f"\nAlpha GD:      {b_final:.12f}")
print(f"Alpha OLS:     {b_ols:.12f}")
print(f"Difference:    {abs(b_final - b_ols):.12f}")

print(f"\nCost GD:       {compute_cost(x, y, w_final, b_final):.15f}")
print(f"Cost OLS:      {compute_cost(x, y, w_ols, b_ols):.15f}")

print("\n--- Numerical Validation ---")

print("Beta match:", np.isclose(w_final, w_ols, rtol=0, atol=1e-4))
print("Alpha match:", np.isclose(b_final, b_ols, rtol=0, atol=1e-7))