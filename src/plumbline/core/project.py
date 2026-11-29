"""Project files: everything needed to reopen a calibration session."""
from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

from .calibrate import ModelOptions
from .detect import Detection
from .targets import Target

from datetime import date


def due_date(calibrated_on: str | None, months: int) -> str | None:
    """Calendar date `months` after `calibrated_on` (ISO), clamped to the end of shorter months."""
    if not calibrated_on or months <= 0:
        return None
    d = date.fromisoformat(calibrated_on)
    index = d.month - 1 + months
    year, month = d.year + index // 12, index % 12 + 1
    for day in (d.day, 30, 29, 28):
        try:
            return date(year, month, day).isoformat()
        except ValueError:
            continue
    return None


def is_due(due: str | None, today: date | None = None) -> bool:
    return bool(due) and date.fromisoformat(due) <= (today or date.today())


FORMAT = "plumbline-project/1"
SUFFIX = ".plumbline"


@dataclass
class ExtraCamera:
    """Camera 3, 4, ...: its images, one per set and in set order, and its own lens settings if it has them."""
    image_paths: list[str] = field(default_factory=list)
    detections: list[Detection] = field(default_factory=list)
    options: ModelOptions | None = None

    def to_dict(self) -> dict:
        return {"image_paths": list(self.image_paths), "detections": [d.to_dict() for d in self.detections],
                **({"options": self.options.to_dict()} if self.options else {})}

    @staticmethod
    def from_dict(data: dict) -> "ExtraCamera":
        return ExtraCamera(list(data.get("image_paths", [])), [Detection.from_dict(d) for d in data.get("detections", [])],
                           ModelOptions.from_dict(data["options"]) if data.get("options") else None)


@dataclass
class Project:
    target: Target | None = None
    options: ModelOptions = field(default_factory=ModelOptions)
    detections: list[Detection] = field(default_factory=list)
    image_paths: list[str] = field(default_factory=list)
    excluded: set[int] = field(default_factory=set)
    path: str | None = None
    last_rms_point: float | None = None
    title: str | None = None  # the name the user sees; file names are built from it
    revision: int = 0  # number of the last export, 0 = never exported
    export_signature: str | None = None  # fingerprint of the result of the last export
    exported_on: str | None = None  # ISO date of the last export, taken as the calibration date
    recheck_months: int = 0  # remind to calibrate again after this many months, 0 = no reminder
    # A second camera looking at the same board. Image i of camera 2 was taken together with image i of camera 1.
    second_camera: bool = False
    second_image_paths: list[str] = field(default_factory=list)
    second_detections: list[Detection] = field(default_factory=list)
    second_options: ModelOptions | None = None  # camera 2's own lens settings; None = the same as camera 1

    more_cameras: list[ExtraCamera] = field(default_factory=list)  # cameras 3, 4, ...; only with a second camera
    # Two cameras: pairs of images kept out of the calibration, to check its result with. Two lists, one per camera.
    check_detections: list[list[Detection]] = field(default_factory=list)

    # Boards of the same kind in every image, numbered on from the first (see core.boards).
    board_count: int = 1
    board_detections: list[list[Detection]] = field(default_factory=list)   # boards 2, 3, ...: one list per board
    boards_fixed: bool = False      # the boards are fixed to each other and are solved as one object (see core.rigid)

    def per_board(self) -> list[list[Detection]]:
        """Every board's detections, board 1 first; boards not yet looked for are left out."""
        return self.per_board_of(0)

    def per_board_of(self, camera: int) -> list[list[Detection]]:
        """One camera's detections of every board, board 1 first.

        The further boards are kept as one list per board that runs through all cameras' images, camera 1's
        first. Boards not yet looked for in every image are left out.
        """
        own = self.detections_of(camera)
        sizes = [len(self.detections_of(c)) for c in range(self.camera_count)]
        start = sum(sizes[:camera])
        full = [d[start:start + len(own)] for d in self.board_detections[:self.board_count - 1] if len(d) == sum(sizes)]
        return [own] + (full if len(full) == self.board_count - 1 else [])

    def drop_check(self) -> None:
        self.check_detections = []

    @property
    def camera_count(self) -> int:
        return 1 + (1 + len(self.more_cameras) if self.second_camera else 0)

    def options_of(self, camera: int) -> ModelOptions:
        own = None if camera == 0 else self.second_options if camera == 1 else self.more_cameras[camera - 2].options
        return own if own is not None else self.options

    def set_options(self, camera: int, options: ModelOptions | None) -> None:
        """A camera's own lens settings; None for a camera after the first means the same as camera 1."""
        if camera == 0:
            self.options = options
        elif camera == 1:
            self.second_options = options
        else:
            self.more_cameras[camera - 2].options = options

    def paths_of(self, camera: int) -> list[str]:
        return self.image_paths if camera == 0 else self.second_image_paths if camera == 1 \
            else self.more_cameras[camera - 2].image_paths

    def detections_of(self, camera: int) -> list[Detection]:
        return self.detections if camera == 0 else self.second_detections if camera == 1 \
            else self.more_cameras[camera - 2].detections

    def set_detections(self, camera: int, detections: list[Detection]) -> None:
        if camera == 0:
            self.detections = detections
        elif camera == 1:
            self.second_detections = detections
        else:
            self.more_cameras[camera - 2].detections = detections

    def add_camera(self) -> int:
        """Add a camera after the last one; returns its position, counted from 0."""
        if not self.second_camera:
            self.second_camera = True
        else:
            self.more_cameras.append(ExtraCamera(options=replace(self.options) if self.second_options is not None else None))
        return self.camera_count - 1

    def remove_last_camera(self) -> None:
        if self.more_cameras:
            self.more_cameras.pop()
        elif self.second_camera:
            self.second_camera, self.second_image_paths, self.second_detections, self.second_options = False, [], [], None

    @property
    def pair_count(self) -> int:
        """Rows of the table: images of one camera, or sets of images taken together by several."""
        return max(len(self.paths_of(c)) for c in range(self.camera_count))

    def due_date(self) -> str | None:
        """ISO date from which this camera should be calibrated again, or None."""
        return due_date(self.exported_on, self.recheck_months)

    @property
    def name(self) -> str:
        if self.title:
            return self.title
        return Path(self.path).stem if self.path else "Untitled"

    def revision_for(self, signature: str) -> int:
        """Revision an export of a result with this fingerprint gets. Same result, same revision."""
        if self.revision and signature == self.export_signature:
            return self.revision
        return self.revision + 1

    def to_dict(self) -> dict:
        return {
            "format": FORMAT,
            "target": self.target.to_dict() if self.target else None,
            "options": self.options.to_dict(),
            "image_paths": list(self.image_paths),
            "detections": [d.to_dict() for d in self.detections],
            "excluded": sorted(self.excluded),
            "last_rms_point": self.last_rms_point,
            "title": self.title,
            "revision": self.revision,
            "export_signature": self.export_signature,
            "exported_on": self.exported_on,
            "recheck_months": self.recheck_months,
            **({"second_camera": {"image_paths": list(self.second_image_paths),
                                  "detections": [d.to_dict() for d in self.second_detections],
                                  **({"options": self.second_options.to_dict()} if self.second_options else {})}}
               if self.second_camera else {}),
            **({"more_cameras": [c.to_dict() for c in self.more_cameras]} if self.second_camera and self.more_cameras else {}),
            **({"check_detections": [[d.to_dict() for d in one] for one in self.check_detections]}
               if self.check_detections else {}),
            **({"board_count": self.board_count, "boards_fixed": self.boards_fixed,
                "board_detections": [[d.to_dict() for d in one] for one in self.board_detections]}
               if self.board_count > 1 else {}),
        }

    def save(self, path: str | None = None) -> None:
        path = path or self.path
        if not path:
            raise ValueError("no path to save to")
        Path(path).write_text(json.dumps(self.to_dict()), encoding="utf-8")
        self.path = str(path)

    @staticmethod
    def load(path: str) -> "Project":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format") != FORMAT:
            raise ValueError("This file is not a Plumbline project, or was made by a newer version.")
        return Project(
            target=Target.from_dict(data["target"]) if data.get("target") else None,
            options=ModelOptions.from_dict(data.get("options", {})),
            image_paths=list(data.get("image_paths", [])),
            detections=[Detection.from_dict(d) for d in data.get("detections", [])],
            excluded=set(data.get("excluded", [])),
            path=str(path),
            last_rms_point=data.get("last_rms_point"),
            title=data.get("title"),
            revision=int(data.get("revision") or 0),
            export_signature=data.get("export_signature"),
            exported_on=data.get("exported_on"),
            recheck_months=int(data.get("recheck_months") or 0),
            second_camera="second_camera" in data,
            second_image_paths=list((data.get("second_camera") or {}).get("image_paths", [])),
            second_detections=[Detection.from_dict(d) for d in (data.get("second_camera") or {}).get("detections", [])],
            second_options=(ModelOptions.from_dict(data["second_camera"]["options"])
                            if (data.get("second_camera") or {}).get("options") else None),
            more_cameras=[ExtraCamera.from_dict(c) for c in data.get("more_cameras", [])] if "second_camera" in data else [],
            check_detections=[[Detection.from_dict(d) for d in one] for one in data.get("check_detections", [])],
            board_count=int(data.get("board_count", 1)),
            boards_fixed=bool(data.get("boards_fixed", False)),
            board_detections=[[Detection.from_dict(d) for d in one] for one in data.get("board_detections", [])],
        )
