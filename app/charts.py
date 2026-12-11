import io

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from settings import COLORS, STATES

GRAY = "#4B5563"
INK = "#263238"
LINE = "#E5E7EB"
BLUE = "#38BDF8"
ORANGE = "#FB923C"
PURPLE = "#A78BFA"
GRID = "#1F2937"
BASE = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(size=14, color="#E5E7EB"))


def rgba(hex_color, alpha):
    value = hex_color.lstrip("#")
    r, g, b = (int(value[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def styled(fig, height, top=None, **layout):
    top = top if top is not None else (50 if layout.get("title") else 10)
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=top, b=10), **BASE, **layout)
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID)
    return fig


def mini_figure(windows):
    ts = pd.to_datetime(windows["ts"], format="ISO8601")
    fig = go.Figure()
    for code, name in STATES.items():
        fig.add_trace(go.Scatter(
            x=ts, y=windows["state"].eq(code).map({True: 1.0, False: None}), mode="lines", fill="tozeroy",
            line=dict(width=0, shape="hv"), fillcolor=rgba(COLORS[code], 0.14), name=f"Status {name}", hoverinfo="skip",
        ))
    fig.add_trace(go.Scatter(x=ts, y=windows["p_lelah"] + windows["p_bahaya"], name="Drowsiness probability",
                             line=dict(color=LINE, width=2.5)))
    fig.add_trace(go.Scatter(x=ts, y=windows["perclos"], name="PERCLOS", line=dict(color=BLUE, width=1.6)))
    return styled(fig, 240, hovermode="x unified", showlegend=True, legend=dict(orientation="h", y=1.15, x=0),
                  yaxis=dict(range=[0, 1.02], tickformat=".0%", title="Percent"), xaxis=dict(title="Time"))


def state_bands(fig, ts, states, row=1):
    for code, name in STATES.items():
        fig.add_trace(go.Scatter(
            x=ts, y=states.eq(code).map({True: 1.0, False: None}), mode="lines", fill="tozeroy",
            line=dict(width=0, shape="hv"), fillcolor=rgba(COLORS[code], 0.12), name=f"Status {name}", hoverinfo="skip",
        ), row=row, col=1)


def session_figure(windows):
    ts = pd.to_datetime(windows["ts"], format="ISO8601")
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1, row_heights=[0.62, 0.38],
        specs=[[{}], [{"secondary_y": True}]],
        subplot_titles=("Drowsiness probability and PERCLOS", "Temperature and light"),
    )
    state_bands(fig, ts, windows["state"])
    fig.add_trace(go.Scatter(x=ts, y=windows["p_lelah"] + windows["p_bahaya"], name=f"Drowsiness probability ({STATES[1]} + {STATES[2]})",
                             line=dict(color=LINE, width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=ts, y=windows["p_bahaya"], name=f"{STATES[2]} probability",
                             line=dict(color=COLORS[2], width=1.5, dash="dot")), row=1, col=1)
    fig.add_trace(go.Scatter(x=ts, y=windows["perclos"], name="PERCLOS", line=dict(color=BLUE, width=1.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=ts, y=windows["temp"], name="Temperature (°C)", line=dict(color=ORANGE)), row=2, col=1)
    fig.add_trace(go.Scatter(x=ts, y=windows["ldr"], name="LDR (higher = darker)", line=dict(color=PURPLE)),
                  row=2, col=1, secondary_y=True)
    fig.update_yaxes(range=[0, 1.02], tickformat=".0%", title_text="Percent", row=1, col=1)
    fig.update_yaxes(title_text="Temperature (°C)", row=2, col=1)
    fig.update_yaxes(title_text="LDR", row=2, col=1, secondary_y=True)
    fig.update_xaxes(title_text="Time", row=2, col=1)
    fig.update_annotations(font=dict(size=15, color="#E5E7EB"))
    return styled(fig, 660, top=40, hovermode="x unified", legend=dict(orientation="h", y=-0.16))


def share_bar(percent):
    fig = go.Figure()
    for code, name in STATES.items():
        value = percent.get(name, 0.0)
        fig.add_trace(go.Bar(x=[value], y=["Time"], orientation="h", name=name, marker_color=COLORS[code],
                             text=f"{name} {value:.0f}%" if value >= 6 else "", textposition="inside", textfont_size=16))
    return styled(fig, 130, barmode="stack", showlegend=False, xaxis=dict(range=[0, 100], ticksuffix="%", title="Percent of session time"),
                  yaxis=dict(showticklabels=False))


def group_bars(table, key, measure, title):
    values = table[measure].fillna(0)
    colors = [COLORS[2] if ok else GRAY for ok in table["cukup"]]
    labels = [f"{m:.0f} min of data" + ("" if ok else " · not enough data") for m, ok in zip(table["menit"], table["cukup"])]
    fig = go.Figure(go.Bar(x=table[key].astype(str), y=values, marker_color=colors, text=labels, textposition="outside"))
    return styled(fig, 340, title=title, showlegend=False, yaxis=dict(rangemode="tozero", title="Value"), xaxis=dict(title="Group"))


def heatmap_figure(rate, minutes, weekdays):
    hover = [[f"{weekdays[d]} {h:02d}.00 · {minutes.iloc[d, h]:.0f} min of data" for h in range(24)] for d in range(7)]
    fig = go.Figure(go.Heatmap(
        z=rate.values, x=[f"{h:02d}" for h in range(24)], y=weekdays, colorscale=[[0, "#14532D"], [0.5, "#FACC15"], [1, "#EF4444"]],
        hoverongaps=False,
        customdata=hover, hovertemplate="%{customdata}<br>%{z:.2f} " + STATES[2] + " episodes per hour<extra></extra>",
        colorbar=dict(title="episodes/hour"),
    ))
    styled(fig, 360, xaxis_title="Hour", yaxis=dict(autorange="reversed", title="Day"))
    fig.update_layout(plot_bgcolor="#1F2937")
    return fig


def trend_figure(ts, values, colors, verdicts):
    fig = go.Figure(go.Scatter(
        x=ts, y=values, mode="lines+markers", line=dict(color="#94A3B8"), marker=dict(size=13, color=colors),
        text=verdicts, hovertemplate="%{x|%d %b %H:%M}<br>%{text}<br>SAFE %{y:.0f}%<extra></extra>",
    ))
    return styled(fig, 320, yaxis=dict(range=[0, 102], ticksuffix="%", title="SAFE windows"), xaxis=dict(title="Check date"))


def response_figure(trend):
    fig = go.Figure(go.Scatter(
        x=trend["tanggal"], y=trend["rata_rata"], mode="lines+markers", line=dict(color=COLORS[2]),
        customdata=trend["jumlah"], hovertemplate="%{x|%d %b}<br>average %{y:.1f} seconds<br>%{customdata} times<extra></extra>",
    ))
    return styled(fig, 280, yaxis=dict(title="Seconds to pass the test", rangemode="tozero"), xaxis=dict(title="Date"))


def session_png(windows, title):
    ts = pd.to_datetime(windows["ts"], format="ISO8601")
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    for code in STATES:
        top.fill_between(ts, 0, 1, where=windows["state"].eq(code).values, step="post", color=COLORS[code], alpha=0.16, linewidth=0)
    top.plot(ts, windows["p_lelah"] + windows["p_bahaya"], color=INK, linewidth=1.4, label="Drowsiness probability")
    top.plot(ts, windows["perclos"], color="#0284C7", linewidth=1.0, label="PERCLOS")
    top.set_ylim(0, 1.02)
    top.set_title(title)
    top.legend(loc="upper left", fontsize=8)
    bottom.plot(ts, windows["temp"], color="#EF6C00", label="Temperature (°C)")
    bottom.set_ylabel("°C")
    twin = bottom.twinx()
    twin.plot(ts, windows["ldr"], color="#5E35B1", label="LDR")
    twin.set_ylabel("LDR (higher = darker)")
    fig.autofmt_xdate()
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150)
    plt.close(fig)
    return buffer.getvalue()
