"""Find out which board the images show.

Detection needs to be told the pattern: its kind, its counts, its marker family. When that is
set wrong, nothing is found and there is no way forward. This module looks at a few of the images
and works the pattern out:

  markers in the image      ->  which family they are from; then ChArUco, AprilGrid or ArUco grid,
                                with the counts that make the detection work and fit one flat board
  no markers                ->  a checkerboard of whatever size is there, or a grid of circles

What an image cannot say is how large the board is. When the pattern is one Calib.Tools sells, the
sizes are taken from that board; otherwise they are kept from what was set and reported as not
known. The camera's own values do not depend on the size; distances do.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from time import monotonic

import cv2
import numpy as np

from .catalog import stock_boards
from .detect import detect
from .targets import APRILGRID, ARUCO_GRID, ASYMMETRIC_CIRCLES, CHARUCO, CHECKERBOARD, CIRCLES, Target

LOOK_AT = 4            # images looked at to work the pattern out
MOST_COUNT = 30        # squares, tags or circles along one side
NESTED = (50, 100, 250, 1000)
# (family as OpenCV names its largest dictionary, border width in cells, name stem for the smaller ones)
FAMILIES = (
    ("DICT_4X4_1000", 1, "DICT_4X4_"), ("DICT_5X5_1000", 1, "DICT_5X5_"), ("DICT_6X6_1000", 1, "DICT_6X6_"),
    ("DICT_7X7_1000", 1, "DICT_7X7_"), ("DICT_APRILTAG_36h11", 2, None), ("DICT_APRILTAG_36h11", 1, None),
    ("DICT_ARUCO_ORIGINAL", 1, None), ("DICT_APRILTAG_25h9", 1, None), ("DICT_APRILTAG_16h5", 1, None),
    ("DICT_APRILTAG_36h10", 1, None),
)


@dataclass
class Found:
    target: Target
    images: int                      # of the images looked at, how many show it
    looked_at: int
    points: int                      # points found in those images
    sizes_known: bool                # the millimetres come from a Calib.Tools board with this pattern
    same_pattern: list[str] = field(default_factory=list)   # part numbers with this very pattern (sizes may differ)
    seconds: float = 0.0

    def short(self) -> str:
        """For a status line: what it is, and whether its sizes need a look."""
        t = self.target
        what = {CHARUCO: "ChArUco", CHECKERBOARD: "checkerboard", CIRCLES: "circle grid",
                ASYMMETRIC_CIRCLES: "asymmetric circle grid", APRILGRID: "AprilGrid", ARUCO_GRID: "ArUco grid"}[t.kind]
        text = f"{what} {t.squares_x} × {t.squares_y}" + (f", {t.part_number}" if t.part_number else "")
        if len(self.same_pattern) > 1 or not self.sizes_known:
            text += "; check its sizes on the Target tab"
        return text + "."

    def sentence(self) -> str:
        t = self.target
        what = {CHARUCO: "ChArUco", CHECKERBOARD: "Checkerboard", CIRCLES: "Circle grid",
                ASYMMETRIC_CIRCLES: "Asymmetric circle grid", APRILGRID: "AprilGrid", ARUCO_GRID: "ArUco grid"}[t.kind]
        text = f"{what} {t.squares_x} × {t.squares_y}"
        if t.dictionary:
            text += f", {t.dictionary.replace('DICT_', '')}"
        if t.first_marker_id:
            text += f", first ID {t.first_marker_id}"
        if t.part_number:
            text += f" ({t.part_number})"
        text += f": found in {self.images} of {self.looked_at} images looked at."
        if len(self.same_pattern) > 1:
            others = [p for p in self.same_pattern if p != t.part_number]
            text += f" {', '.join(others)} has the same pattern in another size: pick the board you have."
        elif not self.sizes_known:
            text += " The image cannot tell the sizes: check the millimetres."
        return text


def _family_name(stem: str | None, largest: str, ids_needed: int) -> str:
    if stem is None:
        return largest
    return stem + str(next(n for n in NESTED if ids_needed <= n))


def _same_family(dictionary: str | None, largest: str, stem: str | None) -> bool:
    return bool(dictionary) and (dictionary == largest or (stem is not None and dictionary.startswith(stem)))


def _look(gray: np.ndarray, largest: str, border: int):
    params = cv2.aruco.DetectorParameters()
    params.markerBorderBits = border
    corners, ids, _rej = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, largest)),
                                                 params).detectMarkers(gray)
    if ids is None or len(ids) == 0:
        return np.zeros(0, int), np.zeros((0, 4, 2))
    return np.asarray(ids).reshape(-1).astype(int), np.asarray(corners, np.float64).reshape(-1, 4, 2)


def _family(grays):
    """The family most markers of the first images belong to: (largest dictionary, border, stem), or None."""
    best, most = None, 3
    for gray in grays[:2]:
        h, w = gray.shape[:2]
        scale = min(1.0, 1400.0 / max(h, w))                   # telling the family apart does not need every pixel
        small = gray if scale == 1.0 else cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        for largest, border, stem in FAMILIES:
            if hasattr(cv2.aruco, largest):
                n = len(_look(small, largest, border)[0])
                if n > most:
                    best, most = (largest, border, stem), n
        if best is not None:
            break
    return best


def _flat_fit(target: Target, det) -> float:
    """Share of the points that agree with one flat board, within a few pixels (a lens bends this a little)."""
    if det.count < 8:
        return 0.0
    obj = target.object_points()[det.ids][:, :2].astype(np.float64)
    span = float(np.linalg.norm(det.corners.max(axis=0) - det.corners.min(axis=0)))
    _H, mask = cv2.findHomography(obj, det.corners.astype(np.float64), cv2.RANSAC, max(3.0, 0.012 * span))
    return 0.0 if mask is None else float(mask.mean())


def _score(target: Target, grays) -> tuple[int, int]:
    """(images it is found in, points) over the images looked at; an image counts when its points fit one board."""
    images = points = 0
    for gray in grays:
        det = detect(gray, target, "")
        if det.usable and _flat_fit(target, det) > 0.8:
            images += 1
            points += det.count
    return images, points


def _charuco(grays, largest, stem, per_image, sizes: Target | None) -> Target | None:
    """The ChArUco board whose markers these are.

    Where the middles of the markers would lie is known for every count of columns and rows; the counts are
    right when the markers seen lie there, as one flat board. That costs next to nothing to try, so every
    count is tried, and only what fits is handed to the detection to confirm.
    """
    ids, corners = per_image[0]
    lo = min(int(i.min()) for i, _c in per_image)
    hi = max(int(i.max()) for i, _c in per_image)
    available = int(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, largest)).bytesList.shape[0])
    keep = sizes is not None and sizes.kind == CHARUCO and bool(sizes.marker_mm)
    square = sizes.square_mm if keep else 30.0
    ratio = (sizes.marker_mm / sizes.square_mm) if keep else 0.74
    middles = corners.mean(axis=1)
    span = float(np.linalg.norm(middles.max(axis=0) - middles.min(axis=0)))

    def board(sx, sy, first, legacy):
        count = (sx * sy) // 2
        if first + count > available:
            return None
        try:
            return Target(CHARUCO, sx, sy, square, round(square * ratio, 3), _family_name(stem, largest, first + count),
                          legacy, None, first)
        except ValueError:
            return None

    def fits(cand: Target) -> bool:
        inside = (ids >= cand.first_marker_id) & (ids < cand.first_marker_id + cand.marker_count)
        if inside.sum() < 6 or inside.sum() < 0.9 * len(ids):
            return False
        where = np.array([np.asarray(p, np.float64).reshape(4, 3)[:, :2].mean(axis=0) for p in cand.charuco_board().getObjPoints()])
        _H, mask = cv2.findHomography(where[ids[inside] - cand.first_marker_id], middles[inside], cv2.RANSAC,
                                      max(2.0, 0.008 * span))
        return mask is not None and float(mask.mean()) > 0.9

    tries = []
    for sx in range(3, MOST_COUNT + 1):                       # numbering from 0: the usual case
        sy = next((n for n in range(3, MOST_COUNT + 1) if (sx * n) // 2 > hi), None)   # the fewest rows that hold every marker seen
        if sy:
            tries += [(0, (sx * sy) // 2, sx, sy, 0, False), (0, (sx * sy) // 2, sx, sy, 0, True)]
    if lo > 0:                                                # a later board of a set: its numbering starts at a multiple
        for sx in range(3, MOST_COUNT + 1):
            for sy in range(3, MOST_COUNT + 1):
                count = (sx * sy) // 2
                first = (lo // count) * count
                if first and hi < first + count:
                    tries += [(1, count, sx, sy, first, False), (1, count, sx, sy, first, True)]
    gray = grays[0]
    best, best_points = None, 0
    for _later, _count, sx, sy, first, legacy in sorted(tries):     # numbered from 0 first, small boards first
        cand = board(sx, sy, first, legacy)
        if cand is None or not fits(cand):
            continue
        det = detect(gray, cand, "")
        if det.usable and _flat_fit(cand, det) > 0.8:
            if det.count > best_points:
                best, best_points = cand, det.count
            if (not legacy) or best is not cand:
                # Both layouts of one size have been looked at (they sort next to each other): done.
                if legacy or sy % 2:
                    break
    return best


def _grid_layout(kind: str, cols: int, rows: int, step: float) -> np.ndarray:
    """Top-left corner of every tag in ID order, in units of the tag size."""
    out = np.zeros((cols * rows, 2))
    for index in range(cols * rows):
        row, col = divmod(index, cols)
        if kind == APRILGRID:
            row = rows - 1 - row
        out[index] = (col * step, row * step)
    return out


def _grid(largest, border, stem, ids: np.ndarray, corners: np.ndarray, sizes: Target | None) -> Target | None:
    """A grid of tags or markers: the column count under which the tags seen lie on one flat board."""
    order = np.argsort(ids)
    ids, corners = ids[order], corners[order]
    centres = corners.mean(axis=1)
    side = float(np.median(np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2)))
    hops = [np.linalg.norm(centres[k + 1] - centres[k]) for k in range(len(ids) - 1) if ids[k + 1] == ids[k] + 1]
    if not hops or side <= 0:
        return None
    step = float(np.median(hops)) / side                      # tag size plus gap, in tag sizes
    if not 1.02 < step < 3.0:
        return None
    lo, hi = int(ids.min()), int(ids.max())
    span = float(np.linalg.norm(centres.max(axis=0) - centres.min(axis=0)))
    kinds = (APRILGRID, ARUCO_GRID) if "APRILTAG" in largest else (ARUCO_GRID,)
    best = None
    for kind in kinds:
        # In the image the corners of a tag run clockwise from its top-left; Kalibr prints its tags turned half round.
        unit = np.array([[1.0, 1.0], [0.0, 1.0], [0.0, 0.0], [1.0, 0.0]]) if kind == APRILGRID else \
            np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        for cols in range(2, MOST_COUNT + 1):
            for first in sorted({0, (lo // cols) * cols}):
                rows = (hi - first) // cols + 1
                if rows < 2 or rows > MOST_COUNT:
                    continue
                layout = _grid_layout(kind, cols, rows, step)
                obj = np.concatenate([layout[i - first] + unit for i in ids])
                _H, mask = cv2.findHomography(obj, corners.reshape(-1, 2), cv2.RANSAC, max(2.0, 0.008 * span))
                share = 0.0 if mask is None else float(mask.mean())
                # Kalibr numbers from the bottom row, so its first ID cannot be told when the lowest rows are out of view.
                key = (share > 0.9, first == 0, share)
                if best is None or key > best[0]:
                    best = (key, kind, cols, rows, first)
    if best is None or not best[0][0]:
        return None
    _key, kind, cols, rows, first = best
    if sizes is not None and sizes.kind == kind and sizes.squares_x == cols and \
            sizes.first_marker_id <= lo and hi < sizes.first_marker_id + sizes.marker_count:
        # A grid numbered from the bottom row reads the same as the upper rows of a taller one numbered from 0.
        # The image cannot tell; what is set already and holds every tag seen stands.
        rows, first = sizes.squares_y, sizes.first_marker_id
    size = sizes.square_mm if sizes is not None and sizes.kind == kind else 30.0
    try:
        return Target(kind, cols, rows, size, round(size * (step - 1.0), 3), _family_name(stem, largest, first + cols * rows),
                      False, None, first)
    except ValueError:
        return None


def _checkerboard(grays) -> Target | None:
    """The largest checkerboard each image shows; the size most images agree on."""
    flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY | cv2.CALIB_CB_LARGER
    sizes = []
    for gray in grays[:2]:                                     # this search is slow, and two images agree or they do not
        try:
            found, corners, meta = cv2.findChessboardCornersSBWithMeta(gray, (3, 3), flags)
        except cv2.error:
            continue
        if found and meta is not None:
            rows, cols = meta.shape[:2]
            sizes.append((max(rows, cols), min(rows, cols)))
    if not sizes:
        return None
    cols, rows = max(set(sizes), key=lambda s: (sizes.count(s), s[0] * s[1]))
    return Target(CHECKERBOARD, cols + 1, rows + 1, 30.0)


def _circles(grays, current: Target | None) -> Target | None:
    """A grid of circles: sizes Calib.Tools sells and what is set first, then every way of splitting the spots seen."""
    gray = grays[0]
    h, w = gray.shape[:2]
    params = cv2.SimpleBlobDetector_Params()
    params.minArea = 12.0
    params.maxArea = max(5000.0, w * h / 40.0)
    params.minDistBetweenBlobs = 2.0
    spots = len(cv2.SimpleBlobDetector_create(params).detect(gray))
    if spots < 9:
        return None
    tries = [b.target for b in stock_boards() if b.target.is_circles]
    if current is not None and current.is_circles:
        tries.insert(0, current)
    for n in range(spots, max(8, int(0.9 * spots)), -1):        # a few spots may be something else
        for a in range(3, MOST_COUNT + 1):
            if n % a == 0 and 3 <= n // a <= MOST_COUNT and a >= n // a:
                tries.append(Target(CIRCLES, a, n // a, 20.0, 12.0))
            if (2 * n) % a == 0 and a % 2 == 0 and 3 <= (2 * n) // a <= MOST_COUNT:
                tries.append(Target(ASYMMETRIC_CIRCLES, a, (2 * n) // a, 20.0, 12.0))
    # A large grid contains every smaller one, and the detection would be content with a corner of it:
    # the grids with the most circles are tried first, and none with more circles than there are spots.
    tries = sorted((t for t in tries if t.corner_count <= spots + 2), key=lambda t: -t.corner_count)
    seen = set()
    for cand in tries:
        key = (cand.kind, cand.squares_x, cand.squares_y)
        if key in seen:
            continue
        seen.add(key)
        if any(detect(g, cand, "").usable for g in grays[:3]):   # the whole grid has to be in view: one image may cut it
            return cand
    return None


def _with_sizes(found: Target, current: Target | None) -> tuple[Target, bool, list[str]]:
    """Take the millimetres from a Calib.Tools board with this very pattern, when there is one."""
    def same(t: Target) -> bool:
        if (t.kind, t.squares_x, t.squares_y, t.first_marker_id, t.legacy_pattern) != \
                (found.kind, found.squares_x, found.squares_y, found.first_marker_id, found.legacy_pattern):
            return False
        if not found.dictionary:
            return True
        stem = found.dictionary.rsplit("_", 1)[0] if found.dictionary[-1].isdigit() and "APRILTAG" not in found.dictionary \
            and "ORIGINAL" not in found.dictionary else found.dictionary
        return bool(t.dictionary) and t.dictionary.startswith(stem)

    matches = [b.target for b in stock_boards() if same(b.target)]
    if current is not None and same(current):
        if current.part_number or not matches:
            # What was set already is this pattern: its sizes stand.
            return current, bool(current.part_number), [m.part_number for m in matches]
    if matches:
        return matches[0], True, [m.part_number for m in matches]
    return found, False, []


def recognise(grays: list[np.ndarray], current: Target | None = None) -> Found | None:
    """Work out the board from a few grey images. None when nothing is recognised."""
    started = monotonic()
    grays = [g for g in grays if g is not None][:LOOK_AT]
    if not grays:
        return None
    found = None
    family = _family(grays)
    if family is not None:
        largest, border, stem = family
        per_image = sorted((_look(g, largest, border) + (g,) for g in grays), key=lambda item: -len(item[0]))
        per_image = [item for item in per_image if len(item[0]) >= 4]
        if per_image:
            by_markers = [g for _i, _c, g in per_image]
            pairs = [(i, c) for i, c, _g in per_image]
            found = _charuco(by_markers, largest, stem, pairs, current)
            if found is None:
                found = _grid(largest, border, stem, pairs[0][0], pairs[0][1], current)
                if found is not None:                          # the rows: every tag seen in any image has to fit
                    hi = max(int(i.max()) for i, _c in pairs)
                    rows = max(found.squares_y, (hi - found.first_marker_id) // found.squares_x + 1)
                    if rows != found.squares_y and rows <= MOST_COUNT:
                        try:
                            found = replace(found, squares_y=rows)
                        except ValueError:
                            pass
    options = [found] if found is not None else [_checkerboard(grays), _circles(grays, current)]
    best = None
    for option in options:
        if option is None:
            continue
        target, known, same = _with_sizes(option, current)
        images, points = _score(target, grays)
        if not images:
            continue
        if best is not None and best.target.kind == CHECKERBOARD and best.target.corner_count >= 20:
            break       # the black squares of a checkerboard also read as a grid of spots; the checkerboard is the board
        # A few circles can pass for a tiny checkerboard: between the two readings, the one with more to show wins.
        if best is None or (images, points) > (best.images, best.points):
            best = Found(target, images, len(grays), points, known, same)
    if best is not None:
        best.seconds = monotonic() - started
    return best
