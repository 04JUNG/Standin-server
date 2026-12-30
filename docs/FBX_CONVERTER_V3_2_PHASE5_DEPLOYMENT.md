# Contabo 변환기 운영

추론과 변환기는 별도 linux/amd64 이미지로 빌드한다. Standin-infra의 배포 스크립트가 기존 비공개 Compose 프로젝트에서 두 서비스를 함께 갱신한다. 변환기는 내부 포트 8001에서만 접근하며 /healthz로 준비 상태를 확인한다.

변환기에 필요한 캐릭터, 프리셋, 라이브러리 볼륨은 읽기 전용으로 유지한다. 새 릴리스에서도 Compose에 지정된 R2 접근 정보와 내부 서비스 주소를 사용한다. 로그는 서버에서 docker compose logs converter로 확인한다.

## 구조화 로그

`Dockerfile.converter`는 `CONVERTER_JSON_LOGS=1`을 기본 설정한다. `standin.converter`의 각
메시지는 JSON 한 줄이며 awslogs가 `/ecs/standin/converter`로 보낸다.

성공 이벤트 `converter_complete`의 검색 키:

```text
service
version
event
conversion_id
source_bvh_sha256
artifact_sha256
task_cold_start
queue_wait_ms
execution_ms
request_total_ms
report
```

입력 BVH 본문, character 경로·바이트, 사용자 파일 내용은 기록하지 않는다. 실패 이벤트도
`conversion_id`, HTTP status, 안전한 error code만 기록한다.

## warm/cold latency 측정

private endpoint에 접근 가능한 환경에서 새 task 직후 probe를 시작한다.

```bash
python scripts/measure_converter_latency.py \
  --base-url http://standin-converter.internal:8001 \
  --bvh /path/to/approved.bvh \
  --warm-iterations 20 \
  --json-out converter-latency.json
```

측정값은 다음을 분리한다.

- probe 시작부터 `/healthz` 준비까지의 `readiness_ms_from_probe_start`
- task의 첫 변환 여부 `first_request.task_cold_start`
- semaphore 대기 `queue_ms`
- Blender 실행·검증 `execution_ms`
- HTTP 전체 `wall_ms`
- warm 20회 p50·p95·max
