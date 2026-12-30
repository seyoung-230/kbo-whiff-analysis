# 2026 한화 이글스 투수 구종 분석

KBO 투구 단위 트래킹 데이터로 구종별 헛스윙 유도력을 분석한 개인 프로젝트입니다.

📄 **[리포트 PDF](report.pdf)**

## 질문

2026시즌 한화 투수의 어떤 구종이 리그 평균보다 헛스윙을 더 잘 만드는가?

## 방법

- 지표: Whiff%, CSW%, Zone%, Chase%, 무브먼트(가속도에서 중력·항력을 제거해 계산)
- 스트라이크존은 루킹 스트라이크 판정 위치에 맞춰 경험적으로 정함
- 헛스윙 확률 모델: 로지스틱 회귀와 그래디언트 부스팅. 2023–2025 학습, 2026 평가
- 투수 × 구종의 (실제 − 기대) 차이는 경험적 베이즈로 축소 추정

## 결과

| 모델 (2026 평가) | AUC | log loss |
|---|---|---|
| 기준선 (구종 평균) | 0.618 | 0.511 |
| 로지스틱 | 0.759 | 0.440 |
| 그래디언트 부스팅 | 0.777 | 0.427 |

헛스윙을 가르는 데에는 구속·무브먼트보다 투구 위치의 기여가 컸습니다.

## 재현

Python과 [Quarto](https://quarto.org)가 필요합니다. 리포트의 한글 글꼴은 `Malgun Gothic`(Windows)입니다.

```powershell
python -m venv baseball-env
.\baseball-env\Scripts\Activate.ps1
pip install -r requirements.txt
python data.py        # 데이터 내려받기
python model.py       # 모델 학습·평가 → model_output/
$env:PYTHONUTF8="1"; $env:PYTHONIOENCODING="utf-8"; $env:QUARTO_PYTHON="$PWD\baseball-env\Scripts\python.exe"
quarto render report.qmd
```

| 파일 | 내용 |
|---|---|
| `data.py` | 데이터 내려받기 |
| `prep.py` | 리포트와 모델이 함께 쓰는 전처리 |
| `model.py` | 헛스윙 확률 모델 |
| `report.qmd` | 리포트 원본 |

## 데이터와 한계

- 데이터: [slothman3878/kbo_playbyplay](https://huggingface.co/datasets/slothman3878/kbo_playbyplay), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). 전처리와 집계를 거쳐 사용했습니다.
- 네이버 문자중계 기반 **비공식** 데이터이며 KBO 공식 자료가 아닙니다.
- 회전수와 릴리스 익스텐션이 없고, 상대 타자와 구장 효과는 통제하지 않았습니다.

AI 코딩 도구(Claude)를 사용해 작성했습니다.
