"""Keep the test suite out of the developer's run.log.

Without this every test run appended thousands of job lines to the same
`run.log` a live server was writing, burying the real run in fixture noise.
Set before any test module imports `runlog`, which reads it at import.
"""
import os
import tempfile
from pathlib import Path

os.environ.setdefault("FORECAST_RUN_LOG",
                      str(Path(tempfile.gettempdir()) / "forecast-tests-run.log"))
