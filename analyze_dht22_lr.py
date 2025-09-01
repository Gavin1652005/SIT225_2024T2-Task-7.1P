import pandas as pd, numpy as np
from sklearn.linear_model import LinearRegression
import plotly.express as px
import plotly.graph_objects as go

CSV_PATH = "dht22_data.csv"   

df_raw = pd.read_csv(CSV_PATH, header=None, names=["timestamp","temperature","humidity"])

df = df_raw[["temperature","humidity"]].dropna().astype(float)

df = df[(df["temperature"]>-20) & (df["temperature"]<80)]
df = df[(df["humidity"]>=0) & (df["humidity"]<=100)]

print("Cleaned rows:", len(df))
print(df.head())

def fit_and_plot(df_use, title_suffix, out_html):
    X = df_use[["temperature"]].values
    y = df_use["humidity"].values

    lr = LinearRegression().fit(X, y)
    r2 = lr.score(X, y)
    slope, intercept = lr.coef_[0], lr.intercept_

    t_min, t_max = float(df_use["temperature"].min()), float(df_use["temperature"].max())
    t_test = np.linspace(t_min, t_max, 100)
    h_pred = lr.predict(t_test.reshape(-1,1))

    fig = px.scatter(df_use, x="temperature", y="humidity", opacity=0.65,
                     title=f"Humidity vs Temperature — {title_suffix} | slope={slope:.4f}, R²={r2:.3f}")
    fig.add_traces(go.Scatter(x=t_test, y=h_pred, name="LR trend"))
    fig.update_layout(xaxis_title="Temperature (°C)", yaxis_title="Humidity (%)")
    fig.write_html(out_html)
    fig.show()

    return slope, r2

print("\n=== ALL samples ===")
s0, r20 = fit_and_plot(df, "ALL", "lr_all.html")

k = max(5, min(10, len(df)//20)) 
df_sorted = df.sort_values("temperature")
df_f1 = df_sorted.iloc[k: len(df_sorted)-k].copy()

print("\n=== FILTER 1 (drop ±{} temps) ===".format(k))
s1, r21 = fit_and_plot(df_f1, f"FILTER1 (±{k})", "lr_filter1.html")

q_lo, q_hi = df["temperature"].quantile([0.10, 0.90])
df_f2 = df[(df["temperature"]>=q_lo) & (df["temperature"]<=q_hi)].copy()

print("\n=== FILTER 2 (10–90% temps) ===")
s2, r22 = fit_and_plot(df_f2, "FILTER2 (10–90%)", "lr_filter2.html")

print("\nSummary (slope, R²):")
print(f"ALL:     {s0:.4f}, {r20:.3f}")
print(f"FILTER1: {s1:.4f}, {r21:.3f}")
print(f"FILTER2: {s2:.4f}, {r22:.3f}")

