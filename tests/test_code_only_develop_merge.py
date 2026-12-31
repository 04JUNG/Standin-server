"""Code-only develop merges must not start an automatic deployment."""
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_code_only_marker_does_not_suppress_develop_ci():
    ci = yaml.safe_load((ROOT / '.github/workflows/ci.yml').read_text())
    triggers = ci.get('on', ci.get(True))
    assert 'develop' in triggers['push']['branches']
    assert '[skip deploy]' not in (ROOT / '.github/workflows/ci.yml').read_text()
