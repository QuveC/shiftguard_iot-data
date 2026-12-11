import math

import pandas as pd

WEEKDAYS = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
LIGHT = ["Terang", "Sedang", "Gelap"]
COLUMNS = ["session_id", "ts", "jam", "hari", "blok", "menit_sesi", "menit", "menit_lelah", "bahaya_mulai", "durasi", "suhu", "cahaya"]


def hour_block(hour):
    start = hour // 2 * 2
    return f"{start:02d}.00–{start + 2:02d}.00"


def duration_bins(edges):
    lowers = [0, *edges]
    labels = [f"{a}–{b} menit" for a, b in zip(lowers, edges)] + [f"> {edges[-1]} menit"]
    return labels, dict(zip(labels, lowers))


def temp_labels(edges):
    return [f"< {edges[0]} °C"] + [f"{a}–{b} °C" for a, b in zip(edges, edges[1:])] + [f"≥ {edges[-1]} °C"]


def prepare(frame, cfg):
    if frame.empty:
        return pd.DataFrame(columns=COLUMNS)
    pattern, env = cfg["patterns"], cfg["environment"]
    ts = pd.to_datetime(frame["ts"], format="ISO8601")
    state = frame["state"]
    previous = state.groupby(frame["session_id"]).shift(fill_value=-1)
    minutes = frame["step_s"] / 60
    elapsed = (ts - pd.to_datetime(frame["started_at"], format="ISO8601")).dt.total_seconds() / 60
    labels, _ = duration_bins(pattern["duration_bins"])
    return pd.DataFrame({
        "session_id": frame["session_id"],
        "ts": ts,
        "jam": ts.dt.hour,
        "hari": ts.dt.day_of_week,
        "blok": ts.dt.hour.map(hour_block),
        "menit_sesi": elapsed,
        "menit": minutes,
        "menit_lelah": minutes * (state == 1),
        "bahaya_mulai": ((state == 2) & (previous != 2)).astype(int),
        "durasi": pd.cut(elapsed, [0, *pattern["duration_bins"], math.inf], right=False, labels=labels),
        "suhu": pd.cut(frame["temp"], [-math.inf, *pattern["temp_bins"], math.inf], right=False, labels=temp_labels(pattern["temp_bins"])),
        "cahaya": pd.cut(frame["ldr"], [-math.inf, *env["ldr_bins"], math.inf], right=False, labels=LIGHT),
    })


def risk(prepared, by, min_minutes):
    table = prepared.groupby(by, observed=False).agg(
        menit=("menit", "sum"), menit_lelah=("menit_lelah", "sum"), episode=("bahaya_mulai", "sum")
    ).reset_index()
    has_data = table["menit"] > 0
    table["bahaya_per_jam"] = (table["episode"] / (table["menit"] / 60)).where(has_data)
    table["persen_lelah"] = (100 * table["menit_lelah"] / table["menit"]).where(has_data)
    table["cukup"] = table["menit"] >= min_minutes
    return table


def heatmap(prepared, min_minutes):
    table = risk(prepared, ["hari", "jam"], min_minutes)
    minutes = table.pivot(index="hari", columns="jam", values="menit").reindex(index=range(7), columns=range(24)).fillna(0)
    rate = table.pivot(index="hari", columns="jam", values="bahaya_per_jam").reindex(index=range(7), columns=range(24))
    return rate.where(minutes >= min_minutes), minutes


def overall_rate(prepared):
    hours = prepared["menit"].sum() / 60
    return prepared["bahaya_mulai"].sum() / hours if hours else 0.0


def risky(table, overall, ratio):
    enough = table[table["cukup"]]
    if len(enough) < 2:
        return enough.iloc[0:0]
    return enough[(enough["bahaya_per_jam"] > 0) & (enough["bahaya_per_jam"] >= ratio * overall)]


def duration_phrase(label, lowers):
    lower = lowers[label]
    return f"pada {label.split('–')[1]} pertama sesi" if lower == 0 else f"setelah {lower} menit bekerja tanpa istirahat"


def headline(prepared, cfg):
    if prepared.empty:
        return None
    pattern = cfg["patterns"]
    overall = overall_rate(prepared)
    blocks = risky(risk(prepared, "blok", pattern["min_minutes"]), overall, pattern["rawan_ratio"])
    durations = risky(risk(prepared, "durasi", pattern["min_minutes"]), overall, pattern["rawan_ratio"])
    _, lowers = duration_bins(pattern["duration_bins"])
    parts = []
    if not blocks.empty:
        parts.append(f"pukul {blocks.loc[blocks['bahaya_per_jam'].idxmax(), 'blok']}")
    if not durations.empty:
        parts.append(duration_phrase(durations.loc[durations["bahaya_per_jam"].idxmax(), "durasi"], lowers))
    return "Risiko Anda paling tinggi " + " dan ".join(parts) + "." if parts else None


def reminder(prepared, cfg, now, elapsed_min):
    if prepared.empty:
        return []
    pattern = cfg["patterns"]
    overall = overall_rate(prepared)
    blocks = risky(risk(prepared, "blok", pattern["min_minutes"]), overall, pattern["rawan_ratio"])
    durations = risky(risk(prepared, "durasi", pattern["min_minutes"]), overall, pattern["rawan_ratio"])
    _, lowers = duration_bins(pattern["duration_bins"])
    messages = []
    block = hour_block(now.hour)
    if block in set(blocks["blok"]):
        messages.append(f"Sekarang pukul {block}, salah satu jam rawan Anda. Pertimbangkan istirahat lebih awal.")
    limits = [lowers[label] for label in durations["durasi"] if lowers[label] > 0]
    if limits and elapsed_min >= min(limits):
        messages.append(
            f"Anda sudah bekerja {elapsed_min:.0f} menit. Risiko Anda biasanya naik setelah {min(limits)} menit, "
            "jadi sebaiknya istirahat sebentar."
        )
    return messages


def response_trend(events):
    frame = events.assign(detik=pd.to_numeric(events["detail"], errors="coerce")).dropna(subset=["detik"])
    if frame.empty:
        return pd.DataFrame(columns=["tanggal", "rata_rata", "jumlah"])
    frame = frame.assign(tanggal=pd.to_datetime(frame["ts"], format="ISO8601").dt.normalize())
    return frame.groupby("tanggal")["detik"].agg(rata_rata="mean", jumlah="size").reset_index()
