# 지뢰찾기 강화학습

가려진 칸의 지뢰 위치를 관측할 수 없는 지뢰찾기 환경에서, Double DQN과 자기 플레이 기반 위험 보정으로 칸을 선택합니다. 9×9 초급 보드의 성능을 검증하고, 더 큰 보드에 직접 전이·교육과정·혼합 학습을 비교했습니다.

## 설치와 실행

Windows 11과 Python 3.11 기준입니다. 저장소를 내려받아 그 폴더에서 PowerShell을 열고 실행합니다. 설치 시 NumPy와 CPU용 PyTorch를 내려받습니다.

```powershell
.\setup_windows.bat
.\.venv\Scripts\python.exe check_setup.py
```

학습된 정책으로 초급과 중급을 재생할 수 있습니다. 창의 `AI step`은 한 칸을 선택하고, `Auto`는 게임을 연속 진행합니다.

```powershell
.\.venv\Scripts\python.exe main.py play --policy dqn --stage 1 --model beginner-r38-88.04.pt --center-first
.\.venv\Scripts\python.exe main.py play --policy dqn --stage 2 --model curriculum.pt --center-first
```

같은 시드와 중앙 첫 클릭으로 중급 160판을 평가합니다. 각 판의 승패와 공개율이 CSV로 저장됩니다.

```powershell
.\.venv\Scripts\python.exe main.py evaluate --policy dqn --stage 2 --model curriculum.pt --episodes 160 --seed 601000000 --center-first --output outputs/curriculum_eval.csv
```

직접 플레이하려면 `main.py play --policy human --stage 1`을, 새 모델을 학습하려면 `main.py train --episodes 3000`을 위와 같은 Python 명령으로 실행합니다. 새 학습의 기본 출력은 `models/dqn.pt`입니다. `main.py --help`에서 명령 옵션을 확인할 수 있습니다.

## 학습된 모델

| 모델 파일 | 검증 결과 |
|---|---|
| [초급 기준 체크포인트 다운로드](./beginner-r38-88.04.pt?raw=true) | 9×9·지뢰 10개 독립 5,000판에서 4,402승(88.04%) |
| [교육과정 체크포인트 다운로드](./curriculum.pt?raw=true) | 같은 새 160판 평가에서 16×16·지뢰 40개 58승(36.25%), 16×30·지뢰 60개 97승(60.63%) |

Git으로 복제하거나 GitHub에서 ZIP을 내려받으면 두 `.pt` 파일이 프로젝트 폴더에 들어 있습니다. 위 실행 명령은 그 위치를 기준으로 합니다.

## 설계와 결과

- 첫 클릭과 이웃 칸을 보호한 뒤 지뢰를 배치합니다. 모델은 공개된 숫자와 미공개 표시를 관측하고, 공개한 칸은 행동 마스크로 제외합니다.
- 합성곱 Q망이 보드 크기에 맞는 점수 지도를 냅니다. 회전·반사한 8개 보드의 점수를 원좌표에서 평균하고, 자기 플레이에서 학습한 지뢰 위험도로 보정합니다.
- 새 안전 칸 공개 보상은 칸당 +1, 지뢰 클릭은 −20, 모든 안전 칸을 열면 +100을 추가로 받습니다. 공개 숫자 기반 풀이기는 별도 진단에 사용합니다.
- 무학습 비교에서 16×16의 지뢰 수를 32개에서 40개로 늘리자 1,000판 승률이 65.30%에서 16.80%로 떨어졌습니다. 같은 새 160판에서 교육과정 학습은 원본 대비 중급 승률을 22.50%에서 36.25%로 높였습니다. 16×30·지뢰 99개에서는 비교한 정책 모두 0승이었습니다.

[일반화 실험의 수치와 검증 조건](./generalization-results.json)에서 환경별 표본 수, 승률, 전체 공개율과 독립 반복 결과를 확인할 수 있습니다.

[프로젝트 보고서 다운로드](./project-report.pptx?raw=true)에는 주제 선정 배경, 학습 설계, 구현, 대조 실험과 한계가 담겨 있습니다.

| 파일 | 역할 |
|---|---|
| `env.py`, `model.py` | 게임 규칙, 학습 정책과 위험 보정 |
| `main.py`, `gui.py` | 학습·평가 명령과 플레이 화면 |
| `auto_research.py`, `research_gui.py` | 자동 커리큘럼 실험과 관리 화면 |
| `generalization_study.py`, `generalization_eval.py`, `generalization_training.py` | 크기·밀도 비교와 추가 학습 실험 |

자동 연구 스크립트의 과거 실험 재개 경로에는 당시 실행 상태와 중간 체크포인트가 필요합니다. 제출 모델의 재생과 평가는 위 명령으로 바로 실행할 수 있습니다.
