"""Several boards of the same kind in every image, each a view of its own."""
import cv2
import numpy as np
import pytest

from plumbline.core import lens, synth
from plumbline.core.boards import board_places, board_targets, excluded_views, image_fit, together
from plumbline.core.calibrate import calibrate
from plumbline.core.detect import Detection
from plumbline.core.targets import CHARUCO, CHECKERBOARD, Target


def rot(v):
    return cv2.Rodrigues(np.asarray(v, np.float64))[0]


# Board 2 hinged to the right edge of board 1 and folded 50 degrees towards the camera.
R_12, T_12 = rot([0, np.deg2rad(-50), 0]), np.array([225.0, 0.0, 0.0])


def two_boards(camera, count=14, seed=3, noise=0.06):
    """Exact projections of two 7 x 5 boards plus pixel noise; points outside the image are dropped."""
    board = Target(CHARUCO, 7, 5, 30.0, 22.0, "DICT_5X5_250")
    wide = Target(CHARUCO, 14, 5, 30.0, 22.0, "DICT_5X5_250")       # only to spread the poses over both boards
    pts = board.object_points().astype(np.float64)
    rng = np.random.default_rng(seed)
    per_board = [[], []]
    for i, (r, t) in enumerate(synth.sample_poses(wide, camera, count, 7)):
        R, t = rot(r), np.asarray(t, np.float64).ravel()
        for b, (Rb, tb) in enumerate(((R, t), (R @ R_12, R @ T_12 + t))):
            p = lens.project(pts, cv2.Rodrigues(Rb)[0].ravel(), tb, camera.K, camera.dist, False)
            ok = (p[:, 0] > 5) & (p[:, 0] < camera.width - 5) & (p[:, 1] > 5) & (p[:, 1] < camera.height - 5)
            per_board[b].append(Detection(f"view-{i + 1:02d}.png", camera.width, camera.height,
                                          np.nonzero(ok)[0].astype(np.int32),
                                          (p[ok] + rng.normal(0, noise, (int(ok.sum()), 2))).astype(np.float32)))
    return board, per_board


def test_the_boards_of_a_set_continue_the_numbering():
    board = Target(CHARUCO, 7, 5, 30.0, 22.0, "DICT_5X5_250")
    assert [t.first_marker_id for t in board_targets(board, 3)] == [0, 17, 34]
    assert board_targets(board, 1) == [board]
    with pytest.raises(ValueError, match="only has IDs"):
        board_targets(Target(CHARUCO, 11, 8, 30.0, 22.0, "DICT_5X5_50"), 2)
    with pytest.raises(ValueError, match="numbered markers"):
        board_targets(Target(CHECKERBOARD, 10, 7, 25.0), 2)


def test_two_boards_each_a_view_of_its_own(camera):
    board, per_board = two_boards(camera)
    n = len(per_board[0])
    flat = together(per_board)
    assert len(flat) == 2 * n and flat[n].path.endswith("[board 2]") and flat[0].path == "view-01.png"
    one = calibrate(per_board[0], board)
    both = calibrate(flat, board, None, excluded_views({2}, n, 2))
    assert len(both.views) > len(one.views) and {2, n + 2}.isdisjoint(v.index for v in both.views)
    std = lambda r: float(r.uncertainty.std[r.uncertainty.names.index("fx")])     # noqa: E731
    assert std(both) < std(one) and abs(both.fx - camera.K[0, 0]) < 3 * std(both)

    # One row per image: both boards' points and what they are off by, in the same order.
    fit = image_fit(both, per_board, 0)
    assert fit.corner_count == per_board[0][0].count + per_board[1][0].count == len(fit.corners) == len(fit.residuals)
    assert image_fit(both, per_board, 2) is None

    # How board 2 sits to board 1, and how much the images disagree about it.
    (place,) = board_places(both, n, 2)
    assert place.board == 1 and place.images >= 8
    assert place.angle_deg == pytest.approx(50.0, abs=0.3) and np.linalg.norm(place.translation - T_12) < 0.8
    assert 0 < place.place_spread_mm < 1.5 and 0 < place.angle_spread_deg < 0.5
    assert place.to_dict()["board"] == 2


def test_two_boards_in_the_window(tmp_path):
    pytest.importorskip("PySide6")
    import os
    import time

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QSettings, QStandardPaths

    from plumbline.app import MainWindow, create_app
    from plumbline.core.project import Project

    QStandardPaths.setTestModeEnabled(True)
    app = create_app([])
    QSettings().clear()
    camera = synth.default_camera()
    first = Target(CHARUCO, 7, 5, 30.0, 22.0, "DICT_5X5_250")
    second = Target(CHARUCO, 7, 5, 30.0, 22.0, "DICT_5X5_250", first_marker_id=first.marker_count)
    wide = Target(CHARUCO, 14, 5, 30.0, 22.0, "DICT_5X5_250")
    rng = np.random.default_rng(7)
    files = []
    for i, (r, t) in enumerate(synth.sample_poses(wide, camera, 10, 7)):
        R, t = rot(r), np.asarray(t, np.float64).ravel()
        a = synth.render(first, camera, r, t, None).astype(np.float32)
        b = synth.render(second, camera, cv2.Rodrigues(R @ R_12)[0].ravel(), R @ T_12 + t, None).astype(np.float32)
        img = np.where(np.abs(b - 120) > 2, b, a)          # board 2 in front where both cover a pixel
        files.append(str(tmp_path / f"both-{i + 1:02d}.png"))
        cv2.imwrite(files[-1], np.clip(img + rng.normal(0, 2.0, img.shape), 0, 255).astype(np.uint8))

    def settle(bench):
        end, quiet = time.time() + 240, 0
        while time.time() < end and quiet <= 40:
            app.processEvents()
            time.sleep(0.02)
            quiet = 0 if bench._busy() else quiet + 1

    win = MainWindow()
    win.show()
    win.new_project()
    bench = win.bench
    bench._fill_fields(first)
    bench._target_changed()
    assert bench.boards_part.isHidden()

    # With one board per image only board 1 is looked for.
    bench.add_images(files)
    settle(bench)
    alone = bench.result
    assert alone is not None and len(alone.views) <= 10 and bench.table.item(0, 1).text().isdigit()

    # Two boards per image: found again, each board a view of its own, one row per image.
    bench.boards.setValue(2)
    assert bench.project.board_count == 2 and bench.result is None and "marker IDs 17 to 33" in bench.target_hint.text()
    bench.run_detection()
    settle(bench)
    both = bench.result
    assert both is not None and len(both.views) > len(alone.views) and bench.table.rowCount() == 10
    assert "+" in bench.table.item(0, 1).text() and "views of 2 boards" in bench.status.text()
    assert not bench.boards_part.isHidden() and not bench.opt_board.isEnabled()
    angle = bench.boards_grid.itemAtPosition(1, 1).widget().text()
    assert float(angle.split(" ")[0]) == pytest.approx(50.0, abs=0.5)
    fit = bench._view_for(0)
    assert fit.corner_count == sum(one[0].count for one in bench._per_board() if one[0].usable)

    # An image left out is left out with both boards.
    bench._toggle(0)
    settle(bench)
    n = len(bench.project.detections)
    assert {0, n}.isdisjoint(v.index for v in bench.result.views) and bench.table.item(0, 2).text() == "out"

    # Saved and opened again with both boards.
    out = tmp_path / "out"
    out.mkdir()
    bench.export_to(str(out), formats={"json"})
    name = bench.project.name
    import json

    said = json.loads((out / f"{name}-camera.json").read_text())["boards"]
    assert said["per_image"] == 2 and said["seen_from_board_1"][0]["angle_deg"] == pytest.approx(50.0, abs=0.5)
    again = Project.load(str(out / f"{name}.plumbline"))
    assert again.board_count == 2 and len(again.board_detections) == 1 and len(again.board_detections[0]) == 10
    win.open_path(str(out / f"{name}.plumbline"))
    bench = win.bench
    settle(bench)
    assert bench.boards.value() == 2 and bench.result is not None and not bench.boards_part.isHidden()

    # The boards as one object: a tick box that shows with two boards; each further board's place gets a ± of its own.
    assert not bench.boards_fixed.isHidden() and not bench.boards_fixed.isChecked() and "tick" in bench.boards_note.text()
    free = bench.result
    bench.boards_fixed.setChecked(True)
    assert bench.project.boards_fixed and bench.result is None and "Calibrate again" in bench.status.text()
    bench.run_calibration()
    settle(bench)
    one = bench.result
    assert one is not None and one.fixed is not None and not one.fixed.loose and "as one object" in bench.status.text()
    assert [v.index for v in one.views] == [v.index for v in free.views]
    std = lambda r: float(r.uncertainty.std[r.uncertainty.names.index("fx")])     # noqa: E731
    assert std(one) < std(free) and abs(one.fx - camera.K[0, 0]) < 8
    angle = bench.boards_grid.itemAtPosition(1, 1).widget().text()
    assert float(angle.split(" ")[0]) == pytest.approx(50.0, abs=0.3) and float(angle.split("± ")[1]) < 0.2
    assert "one object" in bench.boards_note.text() and bench._view_for(1).corner_count > 0
    bench.export_to(str(out), formats={"json"})
    newest = lambda pattern: max(out.glob(pattern), key=lambda f: f.stat().st_mtime_ns)     # noqa: E731
    said = json.loads(newest("*-camera.json").read_text())["boards"]
    assert said["fixed_to_each_other"] is True and said["fit"]["loose"] is False
    assert said["seen_from_board_1"][0]["place_std_mm"] < 1.0
    assert Project.load(str(newest("*.plumbline"))).boards_fixed is True
    bench.boards_fixed.setChecked(False)
    assert not bench.project.boards_fixed and bench.result is None

    # Back to one board: what was found goes, as with any change of the target.
    bench.boards.setValue(1)
    assert bench.boards_fixed.isHidden()
    assert bench.project.board_count == 1 and not bench.project.board_detections and bench.result is None
    QSettings().setValue("project_counter", 0)


def test_three_boards_each_seen_from_board_1(camera):
    """Board 2 folded forward on the right of board 1, board 3 folded forward on its left."""
    board = Target(CHARUCO, 7, 5, 30.0, 22.0, "DICT_5X5_250")
    wide = Target(CHARUCO, 21, 5, 30.0, 22.0, "DICT_5X5_250")       # board 3, board 1, board 2 laid flat: for the poses only
    pts = board.object_points().astype(np.float64)
    R_13 = rot([0, np.deg2rad(40), 0])
    T_13 = -R_13 @ np.array([225.0, 0.0, 0.0])                     # its right edge 15 mm left of board 1
    rng = np.random.default_rng(5)
    per_board = [[], [], []]
    for i, (r, t) in enumerate(synth.sample_poses(wide, camera, 16, 11)):
        R = rot(r)
        t = R @ np.array([210.0, 0.0, 0.0]) + np.asarray(t, np.float64).ravel()      # board 1 is the middle third
        for b, (Rb, tb) in enumerate(((R, t), (R @ R_12, R @ T_12 + t), (R @ R_13, R @ T_13 + t))):
            p = lens.project(pts, cv2.Rodrigues(Rb)[0].ravel(), tb, camera.K, camera.dist, False)
            ok = (p[:, 0] > 5) & (p[:, 0] < camera.width - 5) & (p[:, 1] > 5) & (p[:, 1] < camera.height - 5)
            per_board[b].append(Detection(f"view-{i + 1:02d}.png", camera.width, camera.height,
                                          np.nonzero(ok)[0].astype(np.int32),
                                          (p[ok] + rng.normal(0, 0.06, (int(ok.sum()), 2))).astype(np.float32)))
    n = len(per_board[0])
    one = calibrate(per_board[0], board)
    two = calibrate(together(per_board[:2]), board)
    three = calibrate(together(per_board), board)
    std = lambda r: float(r.uncertainty.std[r.uncertainty.names.index("fx")])     # noqa: E731
    print("views", len(one.views), len(two.views), len(three.views), "fx", one.fx, two.fx, three.fx,
          "std", std(one), std(two), std(three))
    assert len(three.views) > len(two.views) > len(one.views)
    assert std(three) < std(two) < std(one) and abs(three.fx - camera.K[0, 0]) < 3 * std(three)
    assert together(per_board)[2 * n].path.endswith("[board 3]")
    second, third = board_places(three, n, 3)
    print("board 2", second.images, second.angle_deg, second.translation, "board 3", third.images, third.angle_deg, third.translation)
    assert (second.board, third.board) == (1, 2) and second.images >= 6 and third.images >= 6
    assert second.angle_deg == pytest.approx(50.0, abs=0.4) and np.linalg.norm(second.translation - T_12) < 1.0
    assert third.angle_deg == pytest.approx(40.0, abs=0.4) and np.linalg.norm(third.translation - T_13) < 1.0
    # An image left out is left out with all three boards.
    assert excluded_views({1}, n, 3) == {1, n + 1, 2 * n + 1}


def grid_pair(kind, fold_deg, gap_mm, count=10):
    """Rendered images of two 4 x 3 marker grids, board 2 to the right of board 1; returns boards, what was found, where board 2 is."""
    from plumbline.core.detect import detect
    from plumbline.core.targets import APRILGRID, ARUCO_GRID

    camera = synth.default_camera()
    code, dictionary = (APRILGRID, "DICT_APRILTAG_36h11") if kind == "aprilgrid" else (ARUCO_GRID, "DICT_5X5_250")
    first, wide = Target(code, 4, 3, 40.0, 12.0, dictionary), Target(code, 8, 3, 40.0, 12.0, dictionary)
    boards = board_targets(first, 2)
    assert boards[1].first_marker_id == 12
    fold, T = rot([0, np.deg2rad(-fold_deg), 0]), np.array([4 * 52.0 + gap_mm, 0.0, 0.0])
    rng = np.random.default_rng(9)
    per_board = [[], []]
    for i, (r, t) in enumerate(synth.sample_poses(wide, camera, count, 7)):
        R, t = rot(r), np.asarray(t, np.float64).ravel()
        a = synth.render(boards[0], camera, r, t, None).astype(np.float32)
        b = synth.render(boards[1], camera, cv2.Rodrigues(R @ fold)[0].ravel(), R @ T + t, None).astype(np.float32)
        img = np.where(np.abs(b - 120) > 2, b, a)          # board 2 in front where both cover a pixel
        img = np.clip(img + rng.normal(0, 2.0, img.shape), 0, 255).astype(np.uint8)
        for k in range(2):
            per_board[k].append(detect(img, boards[k], f"both-{i + 1:02d}.png"))
    return camera, boards, per_board, T


@pytest.mark.parametrize("kind", ["aprilgrid", "aruco_grid"])
def test_two_marker_grids_found_in_rendered_images(kind):
    """Each board is found by its own numbers in an image that shows both, and neither takes the other's markers."""
    camera, boards, per_board, T = grid_pair(kind, 20.0, 60.0)
    usable = [sum(d.usable for d in dets) for dets in per_board]
    print(kind, "usable", usable, "points", [sum(d.count for d in dets) for dets in per_board])
    assert min(usable) >= 8
    # Corner numbers stay inside one board: 4 corners for each of its 12 markers.
    assert all(d.ids.max() < 48 for dets in per_board for d in dets if d.count)
    result = calibrate(together(per_board), boards[0])
    (place,) = board_places(result, 10, 2)
    print(kind, "fx", result.fx, "rms", result.rms_point, "angle", place.angle_deg, "at", place.translation, "from", place.images,
          "far", result.far.matters if result.far else None)
    assert result.rms_point < 0.2 and abs(result.fx - camera.K[0, 0]) < 12
    assert place.images >= 8 and place.angle_deg == pytest.approx(20.0, abs=0.6) and np.linalg.norm(place.translation - T) < 1.5
    assert result.far is None or not result.far.matters


@pytest.mark.parametrize("kind", ["aprilgrid", "aruco_grid"])
def test_a_board_in_front_of_another_hides_part_of_a_marker(kind):
    """Board 2 folded towards the camera covers the edge of board 1 in some images.

    A marker that is partly covered is still read, with corners a few pixels out. Nothing at
    detection can tell (in a wide lens the neighbours disagree by more than that anyway); the
    calibration can, and says so.
    """
    from plumbline.core.findings import far_points

    camera, boards, per_board, _T = grid_pair(kind, 50.0, 10.0)
    result = calibrate(together(per_board), boards[0])
    print(kind, "rms", result.rms_point, "fx", result.fx, "far", result.far and (result.far.dropped, dict(result.far.by_view),
                                                                               result.far.shift, result.far.std, result.far.rms_point))
    assert result.rms_point > 0.3
    assert result.far is not None and result.far.matters and result.far.rms_point < 0.12
    assert 4 in result.far.by_view                         # image 5, board 1: its right-hand column is behind board 2
    said = far_points(result)
    print([f.text for f in said] if isinstance(said, list) else said)
    assert said


def test_several_boards_with_several_cameras(camera):
    """Each board in each set of images is a set of its own: the fit for several cameras takes them as they come."""
    from plumbline.core.group import calibrate_group
    from plumbline.core.rig import calibrate_pair
    from test_group import PLACES, off

    board = Target(CHARUCO, 7, 5, 30.0, 22.0, "DICT_5X5_250")
    wide = Target(CHARUCO, 14, 5, 30.0, 22.0, "DICT_5X5_250")
    pts = board.object_points().astype(np.float64)
    rng = np.random.default_rng(4)
    per_camera = [[[], []] for _ in range(3)]            # [camera][board][set]
    for i, (r, t) in enumerate(synth.sample_poses(wide, camera, 12, 5)):
        R1, t1 = rot(r), np.asarray(t, np.float64).ravel()
        for c, (Rc, Tc) in enumerate(PLACES[:3]):
            for b, (Rb, tb) in enumerate(((np.eye(3), np.zeros(3)), (R_12, T_12))):
                p = lens.project(pts @ Rb.T + tb, cv2.Rodrigues(Rc @ R1)[0].ravel(), Rc @ t1 + Tc, camera.K, camera.dist, False)
                ok = (p[:, 0] > 5) & (p[:, 0] < camera.width - 5) & (p[:, 1] > 5) & (p[:, 1] < camera.height - 5)
                per_camera[c][b].append(Detection(f"cam{c + 1}-{i:02d}.png", camera.width, camera.height,
                                                  np.nonzero(ok)[0].astype(np.int32),
                                                  (p[ok] + rng.normal(0, 0.08, (int(ok.sum()), 2))).astype(np.float32)))
    one = calibrate_group([boards[0] for boards in per_camera], board)
    both = calibrate_group([together(boards) for boards in per_camera], board)
    for name, g in (("one board", one), ("two boards", both)):
        print(name, "sets", len(g.sets), [(round(off(p)[0], 3), round(off(p)[1], 4), round(float(np.linalg.norm(p.std[3:])), 3))
                                          for p in g.placed])
    assert len(both.sets) > len(one.sets)
    for a, b in zip(one.placed, both.placed):
        shift, angle = off(b)
        assert shift < 2.5 * np.linalg.norm(b.std[3:]) and angle < 2.5 * np.rad2deg(np.linalg.norm(b.std[:3]))
        assert np.linalg.norm(b.std[3:]) < 0.8 * np.linalg.norm(a.std[3:])       # more to go on: each camera is placed more firmly
    # Two cameras the same way.
    pair = calibrate_pair(together(per_camera[0]), together(per_camera[1]), board)
    assert np.linalg.norm(pair.translation - PLACES[1][1]) < 3.0


def test_pairs_and_sets_are_counted_per_image_again():
    from plumbline.core.boards import left_per_image, per_image
    from plumbline.core.group import SetResult
    from plumbline.core.rig import PairResult

    # Four images, two boards: board 2 of image i is entry 4 + i.
    pairs = [PairResult(0, 0.10, 60), PairResult(4, 0.30, 20), PairResult(2, 0.20, 50), PairResult(7, 0.05, 40)]
    out = per_image(pairs, 4)
    assert [(q.index, q.points) for q in out] == [(0, 80), (2, 50), (3, 40)]
    assert out[0].rms_point == pytest.approx(np.sqrt((0.01 * 60 + 0.09 * 20) / 80)) and isinstance(out[0], PairResult)
    sets = per_image([SetResult(1, (0, 1), 0.1, 30), SetResult(5, (1, 2), 0.1, 30)], 4)
    assert len(sets) == 1 and sets[0].index == 1 and sets[0].cameras == (0, 1, 2) and sets[0].points == 60
    # An image takes no part only when none of its boards does.
    assert left_per_image([1, 5, 6, 3], 4, 2) == [1]


def test_two_boards_with_two_cameras_in_the_window(tmp_path):
    """Several boards with several cameras: one row per pair, every board of an image together."""
    pytest.importorskip("PySide6")
    import json
    import os
    import time

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QSettings, QStandardPaths

    from plumbline.app import MainWindow, create_app
    from plumbline.core.project import Project
    from test_group import PLACES

    QStandardPaths.setTestModeEnabled(True)
    app = create_app([])
    QSettings().clear()
    camera = synth.default_camera()
    first = Target(CHARUCO, 7, 5, 30.0, 22.0, "DICT_5X5_250")
    second = Target(CHARUCO, 7, 5, 30.0, 22.0, "DICT_5X5_250", first_marker_id=first.marker_count)
    wide = Target(CHARUCO, 14, 5, 30.0, 22.0, "DICT_5X5_250")
    rng = np.random.default_rng(7)
    files = []
    for i, (r, t) in enumerate(synth.sample_poses(wide, camera, 8, 7)):
        R1, t1 = rot(r), np.asarray(t, np.float64).ravel()
        for c, (Rc, Tc) in enumerate(PLACES[:2]):
            R, t = Rc @ R1, Rc @ t1 + Tc
            a = synth.render(first, camera, cv2.Rodrigues(R)[0].ravel(), t, None).astype(np.float32)
            b = synth.render(second, camera, cv2.Rodrigues(R @ R_12)[0].ravel(), R @ T_12 + t, None).astype(np.float32)
            img = np.where(np.abs(b - 120) > 2, b, a)
            files.append(str(tmp_path / f"cam{c + 1}-{i:02d}.png"))
            cv2.imwrite(files[-1], np.clip(img + rng.normal(0, 2.0, img.shape), 0, 255).astype(np.uint8))

    def settle(bench):
        end, quiet = time.time() + 240, 0
        while time.time() < end and quiet <= 40:
            app.processEvents()
            time.sleep(0.02)
            quiet = 0 if bench._busy() else quiet + 1

    win = MainWindow()
    win.show()
    win.new_project()
    bench = win.bench
    bench._fill_fields(first)
    bench._target_changed()
    bench.boards.setValue(2)
    bench.add_images(files)
    assert bench.project.camera_count == 2 and bench.project.board_count == 2 and bench.boards.isEnabled()
    settle(bench)
    rig, n = bench.rig, 8
    assert rig is not None and len(bench.project.per_board_of(1)) == 2
    assert len(rig.pairs) > n                                   # for the fit, each board of each pair is a pair
    shown = bench._together()
    assert len(shown) == n and [q.index for q in shown] == list(range(n))
    assert sum(q.points for q in shown) == sum(q.points for q in rig.pairs)
    assert bench.status.text().startswith(f"Calibrated 2 cameras from {n} pairs (2 boards per image)")
    assert bench.table.rowCount() == n and float(bench.table.item(0, bench.table.columnCount() - 1).text()) < 0.5
    assert f"{n} of {n} pairs, 2 boards per image" in bench.used_note.text()
    assert bench.boards_fixed.isHidden() and not bench.boards_part.isHidden()
    angle = bench.boards_grid.itemAtPosition(1, 1).widget().text()
    assert float(angle.split(" ")[0]) == pytest.approx(50.0, abs=0.5)
    R, T = PLACES[1]
    # Eight pairs do not pin the distance along the view down well: judged by the spread the result states.
    def off(g):
        return (float(np.linalg.norm(g.translation - T)), float(np.rad2deg(np.linalg.norm(cv2.Rodrigues(g.rotation @ R.T)[0]))))

    shift, turn = off(rig)
    print("two boards", round(shift, 2), round(turn, 3), np.round(rig.std[3:], 2), round(rig.apart_std_mm, 2),
          "rms", round(rig.rms_point, 3), "pairs", len(rig.pairs), "points", sum(q.points for q in rig.pairs),
          "worst", round(max(q.rms_point for q in rig.pairs), 3))
    assert shift < min(2.5 * np.linalg.norm(rig.std[3:]), 6.0) and turn < min(2.5 * np.rad2deg(np.linalg.norm(rig.std[:3])), 0.6)
    # The image on show carries the points of both boards, and so does its row.
    det = bench._image_det(0, 1)
    assert det.count == sum(one[0].count for one in bench._per_board(1) if one[0].usable)
    assert bench.table.item(0, 2).text() == str(det.count)

    # One board alone gives the same place.
    bench.boards.setValue(1)
    bench.run_detection()
    settle(bench)
    shift, turn = off(bench.rig)
    print("one board", round(shift, 2), round(turn, 3), np.round(bench.rig.std[3:], 2), round(bench.rig.apart_std_mm, 2),
          "rms", round(bench.rig.rms_point, 3), "pairs", len(bench.rig.pairs), "points", sum(q.points for q in bench.rig.pairs))
    # Fewer pairs: board 1 alone is not in both cameras' images every time.
    assert len(bench.rig.pairs) < n and shift < min(2.5 * np.linalg.norm(bench.rig.std[3:]), 12.0)
    assert "boards per image" not in bench.status.text() and bench.boards_part.isHidden()
    bench.boards.setValue(2)
    bench.run_detection()
    settle(bench)

    # A pair left out is left out with both boards, in both cameras.
    bench._toggle(0)
    settle(bench)
    assert {0, n}.isdisjoint(q.index for q in bench.rig.pairs) and len(bench._together()) == n - 1
    assert bench.table.item(0, bench.table.columnCount() - 1).text() == "out"
    assert f"{n - 1} of {n} pairs" in bench.used_note.text() and "1 not used" in bench.used_note.text()

    # Files: one set per camera with every board's views, and the place of camera 2.
    out = tmp_path / "out"
    out.mkdir()
    bench.export_to(str(out), formats={"json", "report"})
    name = bench.project.name
    written = sorted(p.name for p in out.iterdir())
    assert any("cam1" in f for f in written) and any("cameras" in f and f.endswith(".json") for f in written)
    both = json.loads(next(out.glob("*cameras*.json")).read_text())
    assert both
    again = Project.load(str(next(out.glob("*.plumbline*"))))
    assert again.board_count == 2 and again.camera_count == 2 and len(again.per_board_of(1)) == 2
    win.close()


def test_four_boards_each_seen_from_board_1(camera):
    """The most boards the window takes: two by two, each tilted its own way."""
    from plumbline.core.boards import MOST_BOARDS

    assert MOST_BOARDS == 4
    board = Target(CHARUCO, 7, 5, 30.0, 22.0, "DICT_5X5_250")
    wide = Target(CHARUCO, 14, 10, 30.0, 22.0, "DICT_5X5_250")      # the four laid flat: for the poses only
    pts = board.object_points().astype(np.float64)
    places = [(np.eye(3), np.zeros(3)),
              (rot([0, np.deg2rad(-35), 0]), np.array([225.0, 0.0, 0.0])),                    # right of board 1
              (rot([np.deg2rad(25), 0, 0]), np.array([0.0, 165.0, 0.0])),                     # below it
              (rot([np.deg2rad(15), np.deg2rad(-20), 0]), np.array([235.0, 170.0, 10.0]))]    # across, tilted both ways
    rng = np.random.default_rng(5)
    per_board = [[] for _ in places]
    for i, (r, t) in enumerate(synth.sample_poses(wide, camera, 18, 11)):
        R, t = rot(r), np.asarray(t, np.float64).ravel()
        for b, (Rb, tb) in enumerate(places):
            p = lens.project(pts, cv2.Rodrigues(R @ Rb)[0].ravel(), R @ tb + t, camera.K, camera.dist, False)
            ok = (p[:, 0] > 5) & (p[:, 0] < camera.width - 5) & (p[:, 1] > 5) & (p[:, 1] < camera.height - 5)
            per_board[b].append(Detection(f"view-{i + 1:02d}.png", camera.width, camera.height,
                                          np.nonzero(ok)[0].astype(np.int32),
                                          (p[ok] + rng.normal(0, 0.06, (int(ok.sum()), 2))).astype(np.float32)))
    n = len(per_board[0])
    std = lambda r: float(r.uncertainty.std[r.uncertainty.names.index("fx")])     # noqa: E731
    fits = [calibrate(together(per_board[:k]) if k > 1 else per_board[0], board) for k in range(1, 5)]
    print("views", [len(r.views) for r in fits], "fx", [round(r.fx, 2) for r in fits], "std", [round(std(r), 2) for r in fits])
    assert [std(r) for r in fits] == sorted((std(r) for r in fits), reverse=True)      # each board more pins it down better
    four = fits[-1]
    assert len(four.views) > 3 * n and abs(four.fx - camera.K[0, 0]) < 3 * std(four)
    assert together(per_board)[3 * n].path.endswith("[board 4]")
    found = board_places(four, n, 4)
    assert [p.board for p in found] == [1, 2, 3]
    for place, (Rb, tb) in zip(found, places[1:]):
        angle = np.rad2deg(np.linalg.norm(cv2.Rodrigues(Rb)[0]))
        print("board", place.board + 1, place.images, place.angle_deg, angle, np.linalg.norm(place.translation - tb))
        assert place.images >= 8 and place.angle_deg == pytest.approx(angle, abs=0.4)
        assert np.linalg.norm(place.translation - tb) < 1.0


def test_two_boards_with_a_fisheye_lens_in_rendered_images():
    """Both boards are found by their own numbers through a wide lens, and together they pin the lens down better."""
    from plumbline.core.calibrate import ModelOptions
    from plumbline.core.detect import detect

    camera = synth.fisheye_camera()
    first = Target(CHARUCO, 7, 5, 30.0, 22.0, "DICT_5X5_250")
    wide = Target(CHARUCO, 15, 5, 30.0, 22.0, "DICT_5X5_250")
    boards = board_targets(first, 2)
    fold, T = rot([0, np.deg2rad(-20), 0]), np.array([250.0, 0.0, 0.0])       # 40 mm to the right of board 1: nothing is hidden
    rng = np.random.default_rng(9)
    per_board = [[], []]
    for i, (r, t) in enumerate(synth.sample_poses(wide, camera, 12, 7)):
        R, t = rot(r), np.asarray(t, np.float64).ravel()
        a = synth.render(boards[0], camera, r, t, None).astype(np.float32)
        b = synth.render(boards[1], camera, cv2.Rodrigues(R @ fold)[0].ravel(), R @ T + t, None).astype(np.float32)
        img = np.where(np.abs(b - 120) > 2, b, a)
        img = np.clip(img + rng.normal(0, 2.0, img.shape), 0, 255).astype(np.uint8)
        for k in range(2):
            per_board[k].append(detect(img, boards[k], f"both-{i + 1:02d}.png"))
    assert min(sum(d.usable for d in dets) for dets in per_board) >= 9
    options = ModelOptions(fisheye=True)
    std = lambda r: float(r.uncertainty.std[r.uncertainty.names.index("fx")])     # noqa: E731
    one, both = calibrate(per_board[0], first, options), calibrate(together(per_board), first, options)
    print("fisheye fx", one.fx, "±", std(one), "both", both.fx, "±", std(both), "rms", both.rms_point)
    assert both.options.fisheye and both.rms_point < 0.15 and std(both) < std(one)
    assert abs(both.fx - camera.K[0, 0]) < max(3 * std(both), 1.5)
    assert both.far is None or not both.far.matters
    (place,) = board_places(both, 12, 2)
    assert place.images >= 9 and place.angle_deg == pytest.approx(20.0, abs=0.4) and np.linalg.norm(place.translation - T) < 1.0
