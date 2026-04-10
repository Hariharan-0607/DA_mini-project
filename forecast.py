"""
Product Demand Forecasting using Time Series Analysis
------------------------------------------------------
Objective : Predict future product demand using historical sales data.
Dataset   : retail_sales.csv  (weekly retail units sold, 2021-2024)
Techniques: Simple Moving Average (SMA), Weighted Moving Average (WMA),
            Exponential Smoothing, Linear Trend Analysis
Evaluation: MAE, RMSE, MAPE
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: Load Dataset
# ─────────────────────────────────────────────────────────────────────────────
import os
BASE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(BASE, "retail_sales.csv"), parse_dates=["date"])
df.sort_values("date", inplace=True)
df.reset_index(drop=True, inplace=True)

print("=" * 55)
print("  PRODUCT DEMAND FORECASTING — TIME SERIES ANALYSIS")
print("=" * 55)
print(f"\nDataset Preview (first 5 rows):")
print(df.head().to_string(index=False))
print(f"\nMissing values: {df.isnull().sum().sum()}")
print(f"Total records : {len(df)} weekly entries")
print(f"Date range    : {df['date'].min().date()} → {df['date'].max().date()}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: Prepare Time Series
# ─────────────────────────────────────────────────────────────────────────────
sales = pd.Series(df["units_sold"].values, index=pd.DatetimeIndex(df["date"]))
dates = sales.index
n     = len(sales)

print(f"\nDescriptive Statistics:")
print(f"  Mean   : {sales.mean():.1f} units/week")
print(f"  Median : {sales.median():.1f} units/week")
print(f"  Std Dev: {sales.std():.1f}")
print(f"  Min    : {sales.min()} units")
print(f"  Max    : {sales.max()} units")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: Apply Forecasting Models
# ─────────────────────────────────────────────────────────────────────────────

# Simple Moving Average — 4 week and 12 week
sma4  = sales.rolling(window=4).mean().shift(1)
sma12 = sales.rolling(window=12).mean().shift(1)

# Weighted Moving Average — 4 week (recent weeks get higher weight)
weights = np.arange(1, 5)   # [1, 2, 3, 4]
wma4 = sales.rolling(window=4).apply(
    lambda x: np.dot(x, weights) / weights.sum(), raw=True
).shift(1)

# Exponential Smoothing (alpha = 0.3)
def exp_smooth(series, alpha=0.3):
    result = [series.iloc[0]]
    for val in series.iloc[1:]:
        result.append(alpha * val + (1 - alpha) * result[-1])
    return pd.Series(result, index=series.index).shift(1)

exp = exp_smooth(sales, alpha=0.3)

# Linear Trend (in-sample fit)
x = np.arange(n)
slope, intercept = np.polyfit(x, sales.values, 1)
trend_line = pd.Series(slope * x + intercept, index=dates)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 4: Future Forecast — 12 weeks ahead using Linear Trend
# ─────────────────────────────────────────────────────────────────────────────
future_weeks = 12
future_dates = pd.date_range(
    dates[-1] + pd.Timedelta(weeks=1), periods=future_weeks, freq="W"
)
future_x   = np.arange(n, n + future_weeks)
future_vals = pd.Series(
    (slope * future_x + intercept).round(1), index=future_dates
)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 5: Evaluate Forecast Accuracy
# ─────────────────────────────────────────────────────────────────────────────
def evaluate(actual, pred, name):
    mask = pred.notna()
    a, p = actual[mask], pred[mask]
    mae  = mean_absolute_error(a, p)
    rmse = np.sqrt(mean_squared_error(a, p))
    mape = np.mean(np.abs((a - p) / a)) * 100
    return {"Model": name, "MAE": round(mae, 2),
            "RMSE": round(rmse, 2), "MAPE (%)": round(mape, 2)}

print("\nForecast Accuracy:")
print("-" * 55)
rows = [
    evaluate(sales, sma4,  "SMA-4  (4-week Simple MA)"),
    evaluate(sales, sma12, "SMA-12 (12-week Simple MA)"),
    evaluate(sales, wma4,  "WMA-4  (4-week Weighted MA)"),
    evaluate(sales, exp,   "Exp Smoothing  (α = 0.3)"),
]
acc_df = pd.DataFrame(rows)
for _, r in acc_df.iterrows():
    print(f"  {r['Model']:<30} MAE={r['MAE']:7.2f}  RMSE={r['RMSE']:7.2f}  MAPE={r['MAPE (%)']:5.2f}%")

best = acc_df.loc[acc_df["MAPE (%)"].idxmin()]
print(f"\n  ✔ Best Model → {best['Model']}  (MAPE = {best['MAPE (%)']:.2f}%)")
print("-" * 55)

print(f"\n12-Week Future Forecast (Linear Trend):")
print(future_vals.reset_index().rename(
    columns={"index": "Date", 0: "Forecasted Units"}).to_string(index=False))

# ─────────────────────────────────────────────────────────────────────────────
# STEP 6: Visualize
# ─────────────────────────────────────────────────────────────────────────────
plt.style.use("default")
plt.rcParams.update({
    "figure.facecolor":  "white",
    "axes.facecolor":    "white",
    "axes.edgecolor":    "black",
    "axes.grid":         True,
    "grid.color":        "#cccccc",
    "grid.linestyle":    "--",
    "grid.alpha":        0.6,
    "axes.titlesize":    11,
    "axes.titleweight":  "bold",
    "axes.labelsize":    10,
    "xtick.labelsize":   8,
    "ytick.labelsize":   8,
    "legend.fontsize":   8,
    "legend.framealpha": 0.8,
})

fig = plt.figure(figsize=(16, 14))
fig.suptitle("Product Demand Forecasting — Time Series Analysis",
             fontsize=14, fontweight="bold", y=0.98)
gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.5, wspace=0.35)

# Plot 1: Historical Sales (full width)
ax1 = fig.add_subplot(gs[0, :])
ax1.plot(sales.index, sales.values, color="steelblue", linewidth=1.4, label="Actual Sales")
ax1.fill_between(sales.index, sales.values, alpha=0.15, color="steelblue")
ax1.set_title("Historical Weekly Retail Sales (2021–2024)")
ax1.set_xlabel("Date")
ax1.set_ylabel("Units Sold")
ax1.legend()

# Plot 2: Simple Moving Average
ax2 = fig.add_subplot(gs[1, 0])
ax2.plot(sales.index, sales.values, color="gray",       linewidth=0.8, alpha=0.6, label="Actual")
ax2.plot(sma4.index,  sma4.values,  color="steelblue",  linewidth=1.8, linestyle="--", label="SMA-4")
ax2.plot(sma12.index, sma12.values, color="darkorange", linewidth=1.8, linestyle="--", label="SMA-12")
ax2.set_title("Simple Moving Average (SMA)")
ax2.set_xlabel("Date")
ax2.set_ylabel("Units Sold")
ax2.legend()

# Plot 3: WMA & Exponential Smoothing
ax3 = fig.add_subplot(gs[1, 1])
ax3.plot(sales.index, sales.values, color="gray",    linewidth=0.8, alpha=0.6, label="Actual")
ax3.plot(wma4.index,  wma4.values,  color="green",   linewidth=1.8, linestyle="--", label="WMA-4")
ax3.plot(exp.index,   exp.values,   color="crimson", linewidth=1.8, linestyle="--", label="Exp Smoothing (α=0.3)")
ax3.set_title("WMA & Exponential Smoothing")
ax3.set_xlabel("Date")
ax3.set_ylabel("Units Sold")
ax3.legend()

# Plot 4: All Models vs Actual
ax4 = fig.add_subplot(gs[2, 0])
ax4.plot(sales.index,      sales.values,      color="black",      linewidth=1.2, label="Actual")
ax4.plot(sma4.index,       sma4.values,       color="steelblue",  linewidth=1.4, linestyle="--", label="SMA-4")
ax4.plot(wma4.index,       wma4.values,       color="green",      linewidth=1.4, linestyle="--", label="WMA-4")
ax4.plot(exp.index,        exp.values,        color="crimson",    linewidth=1.4, linestyle="--", label="Exp Smooth")
ax4.plot(trend_line.index, trend_line.values, color="darkorange", linewidth=1.6, linestyle=":",  label="Linear Trend")
ax4.set_title("All Models vs Actual Demand")
ax4.set_xlabel("Date")
ax4.set_ylabel("Units Sold")
ax4.legend(fontsize=7)

# Plot 5: 12-Week Future Forecast
ax5 = fig.add_subplot(gs[2, 1])
ax5.plot(sales.index[-52:], sales.values[-52:], color="steelblue", linewidth=1.4, label="Historical (last 1yr)")
ax5.plot(future_dates, future_vals.values, color="crimson", linewidth=2.2,
         linestyle="--", label=f"Forecast (next {future_weeks} weeks)")
ax5.fill_between(future_dates, future_vals * 0.9, future_vals * 1.1,
                 alpha=0.2, color="crimson", label="±10% Confidence Band")
ax5.axvline(dates[-1], color="black", linestyle=":", linewidth=1.2, label="Forecast Start")
ax5.set_title(f"12-Week Future Demand Forecast")
ax5.set_xlabel("Date")
ax5.set_ylabel("Units Sold")
ax5.legend(fontsize=7)

plt.savefig(os.path.join(BASE, "forecast_results.png"), dpi=150,
            bbox_inches="tight", facecolor="white")
print("\nPlot saved → demand_forecasting/forecast_results.png")
plt.show()
