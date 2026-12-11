import cv2

from common import LEFT_EYE, RIGHT_EYE

FONT = cv2.FONT_HERSHEY_SIMPLEX


def bgr(hex_color):
    value = hex_color.lstrip("#")
    r, g, b = (int(value[i:i + 2], 16) for i in (0, 2, 4))
    return b, g, r


def face_box(landmarks):
    if not landmarks:
        return None
    xs = [point.x for point in landmarks]
    ys = [point.y for point in landmarks]
    return max(0.0, min(xs)), max(0.0, min(ys)), min(1.0, max(xs)), min(1.0, max(ys))


def text(frame, value, origin, scale=0.7, color=(255, 255, 255), thickness=2):
    cv2.putText(frame, value, origin, FONT, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(frame, value, origin, FONT, scale, color, thickness, cv2.LINE_AA)


def centered(frame, value, y, scale, color=(255, 255, 255), thickness=2):
    width = cv2.getTextSize(value, FONT, scale, thickness)[0][0]
    text(frame, value, ((frame.shape[1] - width) // 2, y), scale, color, thickness)


def compose(frame, landmarks, view):
    out = frame.copy()
    height, width = out.shape[:2]
    color = bgr(view.get("color", "#6B7280"))
    if landmarks:
        x0, y0, x1, y1 = face_box(landmarks)
        cv2.rectangle(out, (int(x0 * width), int(y0 * height)), (int(x1 * width), int(y1 * height)), color, 2)
        for index in RIGHT_EYE + LEFT_EYE:
            point = landmarks[index]
            cv2.circle(out, (int(point.x * width), int(point.y * height)), 2, (0, 255, 255), -1)
    band = max(36, height // 11)
    cv2.rectangle(out, (0, 0), (width, band), color, -1)
    title_color = (20, 20, 20) if sum(color) > 450 else (255, 255, 255)
    text(out, view.get("title", ""), (12, int(band * 0.72)), band / 48, title_color, 2)
    if view.get("note"):
        size = cv2.getTextSize(view["note"], FONT, band / 80, 1)[0][0]
        cv2.putText(out, view["note"], (width - size - 12, int(band * 0.68)), FONT, band / 80, title_color, 1, cv2.LINE_AA)
    for i, line in enumerate(view.get("lines", [])):
        text(out, line, (12, band + 30 + i * 28), max(0.5, height / 720))
    if view.get("countdown") is not None:
        centered(out, str(view["countdown"]), height // 2 + 30, height / 160, (255, 255, 255), 6)
    if view.get("big"):
        lines = view["big"] if isinstance(view["big"], (list, tuple)) else [view["big"]]
        top = height - 40 - 34 * len(lines)
        overlay = out.copy()
        cv2.rectangle(overlay, (0, top - 10), (width, height - 22), (0, 0, 0), -1)
        out = cv2.addWeighted(overlay, 0.55, out, 0.45, 0)
        for i, line in enumerate(lines):
            centered(out, line, top + 24 + i * 34, max(0.6, width / 900), (255, 255, 255), 2)
    if view.get("progress") is not None:
        cv2.rectangle(out, (0, height - 12), (width, height), (40, 40, 40), -1)
        cv2.rectangle(out, (0, height - 12), (int(width * min(1.0, view["progress"])), height), color, -1)
    return out
