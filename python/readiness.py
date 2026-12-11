SIAP = "Siap"
KURANG_FIT = "Kurang fit"
ISTIRAHAT = "Sebaiknya istirahat dulu"
LABELS = {SIAP: "Ready", KURANG_FIT: "Not fully fit", ISTIRAHAT: "Take a break first"}


def label(verdict):
    return LABELS.get(verdict, verdict)


def verdict(safe_pct, lelah_pct, bahaya_pct, cfg):
    if bahaya_pct > 0 or lelah_pct >= cfg["istirahat_lelah_min"] * 100:
        return ISTIRAHAT
    if lelah_pct >= cfg["kurang_fit_lelah_min"] * 100 or safe_pct < cfg["siap_safe_min"] * 100:
        return KURANG_FIT
    return SIAP


def summarize(states, perclos, blinks, faceless, cfg, window_s=3.0):
    total = len(states)
    if total == 0 or faceless > total:
        return None
    share = {state: 100 * states.count(state) / total for state in (0, 1, 2)}
    return {
        "verdict": verdict(share[0], share[1], share[2], cfg),
        "safe_pct": round(share[0], 1),
        "lelah_pct": round(share[1], 1),
        "bahaya_pct": round(share[2], 1),
        "perclos": round(100 * sum(perclos) / len(perclos), 1),
        "blink_rate": round(sum(blinks) / len(blinks) / window_s * 60, 1),
    }
