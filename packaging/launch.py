import os
import sys

from plumbline.app import MainWindow, create_app

if __name__ == "__main__":
    app = create_app()
    win = MainWindow()
    if os.environ.get("PLUMBLINE_SMOKE"):
        # Used by the build check: open the window off screen, then leave.
        # Then the whole way from images to a result, with the libraries as they were packed (see plumbline.selfcheck).
        win.show()
        app.processEvents()
        try:
            from plumbline.selfcheck import self_check

            line = f"SMOKE_OK {win.width()} {win.height()} {self_check()}"
            code = 0
        except Exception as exc:   # the build check reads this line; whatever went wrong has to reach it
            line = f"SMOKE_FAILED {win.width()} {win.height()} {type(exc).__name__}: {exc}"
            code = 1
        print(line)
        if os.environ.get("PLUMBLINE_SMOKE_FILE"):  # windowed builds on Windows have no console
            with open(os.environ["PLUMBLINE_SMOKE_FILE"], "w", encoding="utf-8") as fh:
                fh.write(line)
        sys.exit(code)
    win.show()
    sys.exit(app.exec())
