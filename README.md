# ActivitySense API

RandomForest 모델(91.36%) 기반 행동 분류 API

## Railway 배포 방법

1. 이 폴더 전체를 GitHub 새 레포에 올리기
2. railway.app → New Project → Deploy from GitHub
3. 레포 선택 → 자동 배포
4. Settings → Networking → Generate Domain → URL 복사

## API 엔드포인트

### GET /
서버 상태 확인

### POST /predict/window
센서 윈도우 데이터로 예측 (추천)

요청:
```json
{
  "ax": [9.81, ...],  // 50개
  "ay": [0.1, ...],
  "az": [0.2, ...],
  "gx": [0.01, ...],
  "gy": [0.02, ...],
  "gz": [0.01, ...],
  "pitch": [0.1, ...],
  "lux": [100, ...],
  "steps": [0, ...],
  "pressure": [1013, ...]
}
```

응답:
```json
{
  "class_name": "Navigation",
  "emoji": "🚶",
  "confidence": 0.87,
  "probabilities": {
    "Baseline": 0.05,
    "Navigation": 0.87,
    "Watching": 0.03,
    "Typing": 0.05
  }
}
```
