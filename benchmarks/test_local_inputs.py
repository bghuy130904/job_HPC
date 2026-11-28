"""The local inputs can be opened and run outside the repository directory."""

from pathlib import Path
import subprocess
import sys

import pytest

BENCHMARKS = Path(__file__).resolve().parent


@pytest.mark.parametrize("profile", ("quick", "job"))
@pytest.mark.parametrize(
    "name", (
        "aldehyde_cl", "dimmer_cl", "dipole_152", "dipole_cccbdb",
        "dipole_dissociation", "hexanol_cl", "mipc", "retinal", "sie4x4",
        "torsional_pes",
    ),
)
def test_local_input_preview(tmp_path, name, profile):
    script = BENCHMARKS / name / "input_local.py"
    output = tmp_path / "calculation"
    result = subprocess.run(
        [sys.executable, str(script), "--profile", profile, "--dry-run",
         "--output-dir", str(output)],
        cwd=tmp_path, text=True, capture_output=True, check=True,
    )
    assert str(BENCHMARKS / name / "methods") in result.stdout
    assert str(output) in result.stdout
    assert not output.exists()
