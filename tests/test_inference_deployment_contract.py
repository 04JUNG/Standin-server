"""Inference deployment contract for the full Human-Art rescue promotion."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_pose_bundle_runtime_stays_exactly_pinned():
    """번들 계약은 런타임 버전 문자열 완전일치를 요구한다.

    tests/test_pose_contract.py의 manifest 픽스처는 runtime 블록을
    installed_version()으로 만들어 자기 자신과 비교하므로, 범위 핀이
    올려버린 버전을 잡지 못한다. 실제로 onnxruntime이 1.28.0 → 1.29.0으로
    올라가면서 staging 기동이 깨졌다(이미지 e5dc04e).
    """
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8")

    for package in ("onnxruntime", "rtmlib"):
        line = next(
            candidate
            for candidate in requirements.splitlines()
            if candidate.strip().startswith(package)
        )
        assert "==" in line, (
            f"{package}는 번들 manifest의 runtime과 완전일치해야 한다. "
            f"범위 핀은 재빌드만으로 cascade 기동을 깬다: {line!r}"
        )
