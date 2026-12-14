# 6조: RB-Y1 SmolVLA 성공률 향상 (이승준·하헌명·홍제국)

진단·가설·실험 기록 전체는 [PLAN.md](PLAN.md)에 있다(사전 등록 → 결과 → 판정 순서, 기각된 가설 포함). 이 문서는 최종 제출 모델을 처음부터 다시 만드는 순서만 적는다.

## 최종 제출 설정

| 항목 | 값 |
|---|---|
| 출발 모델 | `lerobot/smolvla_base` |
| 시범 | 500개 (task 당 50개, 초기 배치 seed 0~54 범위의 성공 시범) |
| 학습 | 50,000 step, batch 16, seed 1000, 학습률 감쇠 50,000 step. 3시간 54분, 학습 프로세스 VRAM 최대 6,820 MiB |
| 추론 설정 | `--avg-samples 8` (재계획마다 행동 표본 8개의 평균을 실행), 재계획 주기는 기본 50 step |
| 평가 VRAM | 프로세스당 최대 6,053 MiB (nvidia-smi) |
| 평가 시간 | 프로세스 1개로 10개 task 전체 약 15시간 (task 벽시계 합 914분) |
| 공개 seed 결과 (50회 × 10 task, 3회 반복) | 426, 419, 418 / 500 (84.2 ± 0.9 %) |

비교(같은 공개 seed, 2회 반복): 조교 baseline 286 → 결함을 고친 데이터 25,000 step 299·306 → 같은 모델에 표본 8개 평균 350·366 → 50,000 step 369·358 → 50,000 step + 표본 8개 평균 426·419.

## 최종 가중치로 바로 평가

최종 가중치 1개(`pretrained_model` 폴더만)는 Git LFS 로 이 저장소의 `final_weights/pretrained_model/` 에 들어 있다. `model.safetensors` 는 906,712,520 byte 다. **평가는 이 저장소 안에서 실행한다**(`--avg-samples` 는 이 저장소의 `vla_lab/scripts/eval_smolvla.py` 에 추가한 추론 옵션이며, 장면·성공 판정·최대 step 은 바꾸지 않았다).

```bash
git lfs install
git clone -b team6/vla-project https://github.com/HaHeonmyung/robotics_work3.git
cd robotics_work3            # 이미 받았는데 model.safetensors 가 수백 byte 짜리 텍스트라면: git lfs pull
./vla_lab/eval_smolvla.sh --policy-path final_weights/pretrained_model --output ~/vla_lab_runs/eval_final --avg-samples 8
```

Git LFS 로 받을 수 없을 때의 예비: 같은 가중치가 Releases 의 `final` 에 `smolvla_h50k_pretrained_model.zip` 으로도 있다(906,744,907 byte, sha256 `4c5ea866f87cd201e83d3bcd2e1e481472aaab50965c9d09833357cffd0809a1`). `unzip -o smolvla_h50k_pretrained_model.zip -d final_weights` 로 풀면 같은 경로가 된다.

새로 받은 폴더에서 위 평가 명령이 도는 것을 확인했다(2026-12-14, 로그인 없이 위 순서대로 받아 T6 3회 3/3 성공. 받은 model.safetensors 의 sha256 은 88b85f746596d88b384546c152725bfa270dac69b367792a08febc81d104f56f 로 학습 결과와 같다). 로봇·장면 에셋 폴더(`rby1-sim-isaac` 등)는 수업 README 의 폴더 구성대로 저장소와 같은 상위 폴더에 있어야 하며, 다른 곳에 있으면 `RBY1_REPOS_ROOT=<에셋 상위 폴더>` 를 명령 앞에 붙인다.

## 재현 순서

환경 설치와 에셋은 [vla_lab/README.md](../vla_lab/README.md)와 학생용 매뉴얼을 따른다. 아래 명령은 저장소 루트에서 실행한다. `DS=~/datasets/vla_lab`.

### 1. 데이터 (시범 500개)

조교 설정 그대로인 task(T1, T3, T4, T6, T7, T8)와 다시 수집하는 task(T2, T5, T10), 마무리 동작을 바꾼 task(T9)로 나뉜다.

```bash
# 조교 설정 그대로 (task 마다 한 번에 하나씩 실행)
for T in T1 T3 T4 T6 T7 T8; do
  ./vla_lab/collect_oracle.sh --task $T --num-demos 50 --seed-start 0 --output $DS/$T/oracle
  ./export_dataset.sh --output $DS/$T/oracle --format rby1 --validate
done
# T2·T5·T10: 설정은 같다. 우리 조의 첫 수집본은 영상에 로봇이 그려지지 않아 다시 수집했다 (PLAN 16절)
for T in T2 T5 T10; do
  ./vla_lab/collect_oracle.sh --task $T --num-demos 50 --seed-start 0 --output $DS/${T}_vis/oracle
  ./export_dataset.sh --output $DS/${T}_vis/oracle --format rby1 --validate
done
python team6/analysis/robot_visible.py $DS/T2_vis/oracle_raw $DS/T5_vis/oracle_raw $DS/T10_vis/oracle_raw   # "not drawn in 0" 확인
# T9: 서랍을 닫는 마지막 밀기를 손잡이가 아니라 서랍 앞판에서 한다 (PLAN 10절)
ORACLE_T9_FINISH=panel ./vla_lab/collect_oracle.sh --task T9 --num-demos 50 --seed-start 0 --output $DS/T9_panel/oracle
./export_dataset.sh --output $DS/T9_panel/oracle --format rby1 --validate
# 병합
./run_python.sh vla_lab/scripts/merge_datasets.py --inputs $DS/T1/oracle $DS/T2_vis/oracle $DS/T3/oracle $DS/T4/oracle $DS/T5_vis/oracle \
    $DS/T6/oracle $DS/T7/oracle $DS/T8/oracle $DS/T9_panel/oracle $DS/T10_vis/oracle --output $DS/merged/RBY1-T1-T10-vis-T9panel
```

수집을 여러 개 동시에 시작하면 로봇이 그려지지 않은 영상이 나올 수 있다(PLAN 16절). 하나씩 실행하고 `robot_visible.py` 로 확인한다. 평가 seed(100000~100049)는 수집에 쓰지 않는다.

### 2. 학습

```bash
VLA_DATASET_ROOT=$DS/merged/RBY1-T1-T10-vis-T9panel ./vla_lab/train_smolvla.sh --output_dir ~/vla_lab_runs/smolvla_h50k \
    --steps=50000 --policy.scheduler_decay_steps=50000 --save_freq=50000
```

`train_smolvla.sh` 는 조교 래퍼 그대로다(batch 16, seed 1000, PyTorch 메모리 상한 7.0 GB). 바꾼 것은 step 수와 학습률 감쇠 길이뿐이다.

### 3. 평가

```bash
./vla_lab/eval_smolvla.sh --policy-path ~/vla_lab_runs/smolvla_h50k/checkpoints/last/pretrained_model \
    --output ~/vla_lab_runs/eval_final --avg-samples 8
python vla_lab/scripts/failure_analysis.py --eval ~/vla_lab_runs/eval_final
```

`--avg-samples`, `--n-action-steps`, `--blend-steps`, `--noise-scale` 은 우리 조가 `vla_lab/scripts/eval_smolvla.py` 에 추가한 추론 설정이다. 기본값에서는 조교 평가기와 동작이 같다. 평가 환경·seed·성공 판정·최대 step 은 바꾸지 않았다.

## 코드 변경 요약

- `vla_lab/scripts/eval_smolvla.py`: 추론 설정 4개 추가(위).
- `vla_lab/scripts/oracle.py`: 시범 변형용 환경 변수(`ORACLE_T9_FINISH` 등). 기본값은 조교 설정.
- `team6/run_exp*.sh`: 실험별 실행 스크립트. `team6/analysis/`: 진단 스크립트. `team6/results/`: 실험별 결과 요약.
