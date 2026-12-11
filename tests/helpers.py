import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make_config(directory):
    import settings

    config = settings.load(settings.CONFIG_PATH)
    config["storage"] = {"database": str(directory / "live.db"), "profiles": str(directory / "profiles")}
    return config


def make_explainer():
    import explain
    import settings

    return explain.Explainer(explain.dataset_stats(settings.dataset()))


def window(ts, state=0, **extra):
    row = {
        "ts": ts, "ear_rel_mean": 1.0, "perclos": 0.1, "longest_closure_s": 0.2, "mar_max": 0.1, "pitch_delta_max": 0.0,
        "blink_count": 1, "yawn": 0, "face_ratio": 1.0, "temp": 26.0, "hum": 60.0, "ldr": 2500,
        "p_safe": 0.8, "p_lelah": 0.15, "p_bahaya": 0.05, "pred": state, "state": state, "reason": None,
    }
    row.update(extra)
    return row
