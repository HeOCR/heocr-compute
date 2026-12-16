"""TRAIN-only print geometry and reproducible scan simulation."""


def upright(quad, matrix, w, h):
    import numpy as np

    # Invert the registered print-to-capture mapping. The image warp must
    # start at the print's upper left and run right, then down.
    quad = np.asarray(quad, dtype=float)
    matrix = np.asarray(matrix, dtype=float)
    if (
        quad.shape != (4, 2)
        or matrix.shape != (3, 3)
        or not np.isfinite(quad).all()
        or not np.isfinite(matrix).all()
    ):
        raise ValueError("invalid capture geometry")
    try:
        points = np.c_[quad, np.ones(4)] @ np.linalg.inv(matrix).T
    except np.linalg.LinAlgError as exc:
        raise ValueError("singular print mapping") from exc
    if np.any(np.abs(points[:, 2]) < 1e-9):
        raise ValueError("corner at infinity")
    pts = points[:, :2] / points[:, 2:]
    x, y = pts[:, 0], pts[:, 1]
    if not (
        x[1] - x[0] > 5
        and y[3] - y[0] > 5
        and max(abs(x[1] - x[2]), abs(x[0] - x[3]), abs(y[0] - y[1]), abs(y[2] - y[3])) < 0.1
    ):
        raise ValueError("not upright in registered frame")
    if not np.isfinite([w, h]).all() or min(w, h) < 40:
        raise ValueError("undersized warp")


def degrade(image, seed):
    import cv2
    import numpy as np

    rng = np.random.default_rng(seed)
    h, w = image.shape[:2]
    # Small residual skew with an expanded paper field. No mirroring or tag changes.
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-1.3, 1.3), 1)
    x, y = (int(np.ceil(v)) for v in np.abs(m[:, :2]) @ [w, h])
    m[:, 2] += [(x - w) / 2, (y - h) / 2]
    image = cv2.warpAffine(image, m, (x, y), flags=cv2.INTER_CUBIC, borderValue=255)
    if rng.random() < 0.3:
        image = cv2.erode(image, np.ones((2, 2), np.uint8))
    image = cv2.GaussianBlur(image, (5, 5), rng.uniform(0.35, 1.05))
    contrast = rng.uniform(0.73, 1.0)
    grain = rng.normal(0, rng.uniform(1.0, 6.0), image.shape).astype(np.float32)
    image = np.clip(image.astype(np.float32) * contrast + (246 - 255 * contrast) + grain, 0, 255).astype(
        np.uint8
    )
    ok, b = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(60, 93))])
    if not ok:
        raise ValueError("encode")
    return b.tobytes()


def sheet(i):
    import random

    import cv2
    import numpy as np

    r = random.Random(20261215 + i)
    cols = r.randint(6, 23)
    rows = r.randint(18, min(90, 1018 // (cols + 1)))
    pitch = r.randint(23, 42)
    widths = [r.randint(92, 139) for _ in range(cols)]
    left = r.choice([True, False])
    widths[0 if left else -1] += r.randint(20, 70)
    x = [16]
    for w in widths:
        x.append(x[-1] + w)
    img = np.full((32 + pitch * rows, 16 + x[-1]), 255, np.uint8)
    rules = r.randrange(4)
    tags = []
    for j, pos in enumerate(x):
        if rules >= 2 or j % 3 == 0:
            cv2.line(img, (pos, 16), (pos, 16 + pitch * rows), 60, 1)
    for row in range(rows):
        y = 16 + row * pitch
        if rules == 3 or row <= 2 or (rules and row % 8 == 0):
            cv2.line(img, (16, y), (x[-1], y), 64, 1)
        c = 0
        while c < cols:
            span = min(cols - c, r.choice([1, 2, 3, 4])) if row == 0 else 1
            blank = row > 1 and r.random() < 0.13
            if not blank:
                text = str(r.randint(1990, 2029)) if row < 2 else f"{r.randint(1, 99999):,}"
                scale = min(0.027 * pitch, 0.85 * (x[c + span] - x[c]) / (21 * len(text)))
                thick = 1 if pitch < 30 else r.choice([1, 2])
                (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
                cv2.putText(
                    img,
                    text,
                    ((x[c] + x[c + span] - w) // 2, y + (pitch + h) // 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    scale,
                    20,
                    thick,
                    cv2.LINE_AA,
                )
            tags.extend(["ecel" if blank else "fcel"] + ["lcel"] * (span - 1))
            c += span
        tags.append("nl")
    if len(tags) + 1 > 1024:
        raise ValueError("capacity")
    return degrade(img, 10000 + i), tags, True


def targets(table, limit=1024):
    """A clipped prefix must end on a row break and get no artificial end token."""
    from targets import otsl

    if table["cols"] + 1 > limit or table["rows"] * (table["cols"] + 1) > 100000:
        raise ValueError("unsupported dense table size")
    tags = otsl(table, max_tokens=100001)
    if len(tags) + 1 <= limit:
        return tags, True
    width = table["cols"] + 1
    return tags[: limit // width * width], False


def sample(raw_image, item, table, seed):
    """Check a signed capture's orientation, or degrade a declared synthetic print."""
    import cv2
    import numpy as np

    tags, terminal = targets(table)
    kind = item.get("dense_kind")
    image = cv2.imdecode(
        np.frombuffer(raw_image, np.uint8), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION
    )
    if image is None:
        raise ValueError("unreadable dense training image")
    if kind == "synthetic":
        return degrade(image, seed), tags, terminal
    if kind != "capture":
        raise ValueError("expected dense_kind capture or synthetic")
    quad = np.asarray(item.get("quad_px"), dtype=np.float32)
    if quad.shape != (4, 2) or not cv2.isContourConvex(quad):
        raise ValueError("expected four ordered corners")
    w, h = np.linalg.norm(quad[1] - quad[0]), np.linalg.norm(quad[3] - quad[0])
    upright(quad, item.get("print_to_image"), w, h)
    if (
        quad[:, 0].max() < 0
        or quad[:, 0].min() >= image.shape[1]
        or quad[:, 1].max() < 0
        or quad[:, 1].min() >= image.shape[0]
    ):
        raise ValueError("capture outside image")
    ratio = min(1.0, 3508 / max(w, h))
    w, h = round(w * ratio), round(h * ratio)
    if min(w, h) < 1:
        raise ValueError("degenerate output size")
    transform = cv2.getPerspectiveTransform(
        quad, np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    )
    rgb = cv2.imdecode(np.frombuffer(raw_image, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    crop = cv2.warpPerspective(rgb, transform, (w, h), borderValue=(255, 255, 255))
    ok, data = cv2.imencode(".png", crop)
    if not ok:
        raise ValueError("capture encode failed")
    return data.tobytes(), tags, terminal
