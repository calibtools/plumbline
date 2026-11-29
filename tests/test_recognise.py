"""Working out which board the images show."""
import os
import time

import cv2
import numpy as np
import pytest

from plumbline.core import synth
from plumbline.core.catalog import find_board
from plumbline.core.recognise import recognise
from plumbline.core.targets import APRILGRID, ARUCO_GRID, CHARUCO, CHECKERBOARD, CIRCLES, Target

CAMERA = synth.default_camera()


def images(target, count=3, seed=3):
    return [synth.render(target, CAMERA, r, t, np.random.default_rng(i))
            for i, (r, t) in enumerate(synth.sample_poses(target, CAMERA, count, seed))]


def pattern(t):
    return (t.kind, t.squares_x, t.squares_y, t.first_marker_id, t.legacy_pattern)


STOCK = ["CT-CHA-P-200X150-D5", "CT-CHA-P-300X200-T36", "CT-CHA-C-150X100-D5", "CT-APR-P-200X150-T36",
         "CT-CHT-P-200X150-C", "CT-CIR-P-200X150-SYM", "CT-CIR-P-300X200-ASY"]


@pytest.mark.parametrize("part", STOCK)
def test_a_stock_board_is_recognised_with_its_sizes(part):
    truth = find_board(part).target
    found = recognise(images(truth))
    print(part, "->", found.sentence(), f"{found.seconds:.1f} s")
    assert found is not None and pattern(found.target) == pattern(truth)
    assert found.sizes_known and part in found.same_pattern and found.images >= 1
    if len(found.same_pattern) == 1:
        assert found.target == truth                      # its millimetres and its part number with it
    else:
        assert "another size" in found.sentence()         # the image cannot say which of them it is


GENERIC = [
    ("charuco", Target(CHARUCO, 11, 8, 30.0, 22.0, "DICT_5X5_250")),
    ("charuco, old layout", Target(CHARUCO, 9, 6, 30.0, 22.0, "DICT_4X4_250", True)),
    ("charuco of a set", Target(CHARUCO, 12, 9, 60.0, 45.0, "DICT_5X5_1000", False, None, 324)),
    ("aruco grid", Target(ARUCO_GRID, 5, 4, 40.0, 10.0, "DICT_6X6_250")),
    ("aprilgrid as Kalibr prints it", Target(APRILGRID, 6, 6, 88.0, 26.4, "DICT_APRILTAG_36h11")),
    ("checkerboard", Target(CHECKERBOARD, 9, 7, 25.0)),
    ("circles", Target(CIRCLES, 7, 6, 20.0, 12.0)),
]


@pytest.mark.parametrize("name,truth", GENERIC, ids=[g[0] for g in GENERIC])
def test_a_board_nobody_sells_is_recognised_without_its_sizes(name, truth):
    found = recognise(images(truth, 4))
    print(name, "->", found and found.sentence())
    assert found is not None and pattern(found.target) == pattern(truth)
    assert not found.sizes_known and found.target.part_number is None and "check the millimetres" in found.sentence()
    if truth.dictionary:
        # The family is told; any dictionary of that family with enough markers reads the same.
        stem = truth.dictionary.rsplit("_", 1)[0] if truth.dictionary[-1].isdigit() else truth.dictionary
        assert found.target.dictionary.startswith(stem)
    if truth.kind in (ARUCO_GRID, APRILGRID):
        # The gap between tags is measured in the image, as a share of the tag.
        assert found.target.marker_mm / found.target.square_mm == pytest.approx(truth.marker_mm / truth.square_mm, abs=0.03)


def test_what_is_set_already_settles_what_the_image_leaves_open():
    # The same pattern in two sizes: the image shows the pattern, the size stays as set.
    small, large = find_board("CT-CHA-C-110X85-D5").target, find_board("CT-CHA-P-300X200-D5").target
    shots = images(small)
    assert recognise(shots, small).target == small and recognise(shots, large).target == large
    assert set(recognise(shots).same_pattern) == {"CT-CHA-C-110X85-D5", "CT-CHA-P-300X200-D5"}
    # A custom board of the right pattern keeps its own millimetres.
    mine = Target(CHARUCO, 11, 8, 41.5, 30.0, "DICT_5X5_250")
    assert recognise(images(mine), mine).target == mine
    # A grid numbered from its bottom row looks like the upper rows of a taller grid numbered from 0.
    second = Target(APRILGRID, 4, 3, 40.0, 12.0, "DICT_APRILTAG_36h11", False, None, 12)
    shots = images(second, 4)
    blind = recognise(shots).target
    assert (blind.squares_x, blind.squares_y, blind.first_marker_id) == (4, 6, 0)
    assert recognise(shots, second).target == second
    # Whatever was set, a wrong setting is replaced.
    assert pattern(recognise(images(mine), second).target) == pattern(mine)


def test_nothing_to_recognise():
    blank = np.full((480, 640), 128, np.uint8)
    noise = np.random.default_rng(1).integers(0, 255, (480, 640)).astype(np.uint8)
    assert recognise([blank, noise]) is None and recognise([]) is None and recognise([None]) is None


def test_the_window_finds_the_board_when_detection_finds_nothing(tmp_path):
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QSettings, QStandardPaths

    from plumbline.app import MainWindow, create_app

    QStandardPaths.setTestModeEnabled(True)
    app = create_app([])
    QSettings().clear()
    truth = find_board("CT-APR-P-200X150-T36").target
    files = []
    for i, shot in enumerate(images(truth, 8, 5)):
        files.append(str(tmp_path / f"shot-{i + 1:02d}.png"))
        cv2.imwrite(files[-1], shot)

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
    assert bench.project.target.kind == CHARUCO            # a new project starts on a ChArUco board
    bench.add_images(files)
    settle(bench)
    # Nothing was found with the ChArUco settings; the images were looked at, the board set, and the work went on.
    assert bench.project.target == truth and bench.preset.currentData() == "CT-APR-P-200X150-T36"
    assert bench.kind.currentData() == APRILGRID and bench.sx.value() == 6 and bench.sy.value() == 4
    assert sum(d.usable for d in bench.project.detections) >= 6 and bench.result is not None
    assert abs(bench.result.fx - CAMERA.K[0, 0]) < 15
    # What was set is said where it stays readable: with the calibration's result, and on the Target tab.
    assert bench.status.text().endswith("Board from the images: AprilGrid 6 × 4, CT-APR-P-200X150-T36.") and len(bench.status.text()) < 120
    assert bench.status.text().startswith("Calibrated from 8 images")
    assert not bench.found_note.isHidden() and "CT-APR-P-200X150-T36" in bench.found_note.text()

    # Pressing the button when the settings are right changes nothing and says so.
    before = bench.result
    bench.find_btn.click()
    settle(bench)
    assert "The images show the board that is set" in bench.status.text() and bench.result is before

    # Settings changed to something wrong by hand: detection finds nothing, and the board is not looked for
    # a second time behind the user's back; the button does it.
    bench.kind.setCurrentIndex(bench.kind.findData(CHARUCO))
    settle(bench)
    bench.run_detection()
    settle(bench)
    assert bench.project.target.kind == CHARUCO and bench.result is None and bench.tabs.currentIndex() == 0
    assert bench.found_note.isHidden()                     # the settings are no longer the ones the images gave
    assert not any(d.usable for d in bench.project.detections)
    bench.find_btn.click()
    settle(bench)
    assert bench.project.target == truth and bench.result is not None
    assert "Board from the images: AprilGrid 6 × 4" in bench.status.text()

    # Images in which there is no board at all.
    win.new_project()
    bench = win.bench
    blank = str(tmp_path / "blank.png")
    cv2.imwrite(blank, np.full((480, 640), 128, np.uint8))
    bench.add_images([blank])
    settle(bench)
    assert "Could not tell which board" in bench.status.text() and bench.tabs.currentIndex() == 0


def test_the_board_is_found_in_another_cameras_images_when_camera_1_does_not_show_it(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QSettings, QStandardPaths

    from plumbline.app import MainWindow, create_app

    QStandardPaths.setTestModeEnabled(True)
    app = create_app([])
    QSettings().clear()
    truth = find_board("CT-APR-P-200X150-T36").target
    files, rng = [], np.random.default_rng(3)
    for i, shot in enumerate(images(truth, 6, 5)):
        empty = np.clip(120 + rng.normal(0, 2.0, shot.shape), 0, 255).astype(np.uint8)      # camera 1 looks past the board
        for cam, picture in ((1, empty), (2, shot)):
            files.append(str(tmp_path / f"cam{cam}-{i + 1:02d}.png"))
            cv2.imwrite(files[-1], picture)

    def settle(bench):
        end, quiet = time.time() + 240, 0
        while time.time() < end and quiet <= 40:
            app.processEvents()
            time.sleep(0.02)
            quiet = 0 if bench._busy() else quiet + 1

    said = []
    monkeypatch.setattr("plumbline.ui.workbench.QMessageBox.warning", lambda *a: said.append(a[-1]))
    win = MainWindow()
    win.show()
    win.new_project()
    bench = win.bench
    bench.add_images(files)
    settle(bench)
    # The board is set; that camera 1 has nothing to calibrate from is said as for any set without usable images.
    assert len(said) == 1 and said[0].startswith("Only 0 usable images")
    assert bench.project.camera_count == 2 and bench.project.target == truth
    assert "Seen in camera 2's images." in bench.found_note.text()
    assert sum(d.usable for d in bench.project.detections_of(1)) >= 5 and not any(d.usable for d in bench.project.detections)
    win.close()
