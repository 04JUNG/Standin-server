# 남성 부드러운형·통통형 0.8.1

[데스크톱에서 확인한 0.8.0과의 비교](../../docs/qa/body-custom/male-soft.png)

남성 0.8.0의 두 카드 모두 근육량, 근육 부피, 근육 선명도의 기본값은 이미 0이다.
기존의 지방 변형은 가슴 아래 경계와 복근의 골을 그대로 키우고 위팔을 크게 부풀렸다.

0.8.1은 근육이 이완된 기준 표면의 요철부터 줄인다. 위팔에서 팔꿈치로 갈수록
완만하게 가늘어지도록 만들고, 복부와 옆구리는 수평 단면을 기준으로 둥글린다.
머리·손·발은 변형에서 제외한다. 키와 지방에 따라 두 보정량을 보간하고 지방이
0 이하면 원래 형상을 쓴다. 근육 슬라이더로 더한 변형은 유지한다.

## 재현

Blender 5.2.0, Python 3.12와 NumPy, Node 및 패키지가 설치된 Standin-client가 필요하다.
입력은 검증된 0.8.0 남성 원본과 해당 원본으로 만든 9종 SSR2 패키지다.
저장소 루트에서 아래와 같이 실행한다.

```powershell
$src = 'data/diagnostics/staging-character-upgrade-20261111'
$presets = 'data/diagnostics/staging-anatomy-presets-20261111'
$out = 'data/male-soft-presets'
$blender = 'data/tools/blender-5.2.0-windows-x64/blender.exe'
py -3.12 scripts/character_upgrade/build_soft_presets.py $src $presets $out --blender $blender
node scripts/character_upgrade/verify_soft_presets.cjs ../Standin-client $out
py -3.12 -m pytest -q tests/test_male_soft_presets.py
```

## 확인 결과

실제 데스크톱 파서와 평가기로 각 카드의 33개 조절 항목, 지방 51단계, 동시 극단값과
초기화를 포함해 149건씩 검사했다. SSR2 면 뒤집힘을 확인하려면 클라이언트 #245의
`guardFolds` 지원이 필요하다. 기본 자세에서 원본 278,944개 삼각형과 미리보기 메시
모두 뒤집힌 면이 없었다. FBX를 다시 불러와 뼈 54개를 확인했고 팔을 든 자세와 앉은
자세의 정점 좌표가 모두 유한했다.

| 기본 자세 측정값 | 부드러운형 | 통통형 |
| --- | ---: | ---: |
| 위팔 앞뒤 두께 변화 | 131 → 119 mm | 177 → 141 mm |
| 허리 폭 변화 | 328 → 344 mm | 360 → 409 mm |
| 전면 복부 돌출 변화 | +37 mm | +74 mm |
| Blender 투영과 데스크톱의 최대 정점 차이 | 0.098 mm | 0.176 mm |
| FBX 재로드 최대 정점 차이 | 0.00021 mm 이하 | 0.00032 mm 이하 |

위팔은 x=0.30 m, 허리와 복부는 z=1.04 m에서 ±12 mm 구간을 쟀다.
허리는 몸 중심에서 좌우 24 cm 안에 있는 점으로 비교했다.
오차는 두 기본 자세에서 측정한 값이다. 임의 자세의 모든 접촉을 보증하지 않는다.

## 릴리스에 반영할 때

새 ID는 `male-soft-v0-8-1`과 `male-fat-max-v0-8-1`이다. 기존 0.8.0 모델과
저장된 카드, 다른 프리셋은 수정하지 않는다. 출력의 `male/release`는 두 카드만
포함하는 로컬 검증용 패키지다. 전체 카탈로그에 이 두 항목을 통합할 때 기존 기본
캐릭터를 유지한다. `body-models.json`, `characters.json`, `shape-bakes.json`의
참조와 함께 FBX·PNG, 루트의 `male.ssr`, `authoring/male`의 모델과 컨트롤러를
배포 경로와 해시에 맞게 등록한다. 기존 0.8.0 자산에 연결된 스킨을 사용하려면
새 해시와의 호환성 검증이 별도로 필요하다. 저장소 병합만으로 운영 카드는 바뀌지 않는다.
