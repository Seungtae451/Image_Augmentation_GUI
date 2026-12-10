# Image Augmentation GUI

**Learning to Fold: prizewinning solution at LeHome Challenge 2026** ([논문](https://arxiv.org/abs/2606.27163), [공식 코드](https://github.com/IliaLarchenko/lehome_solution))에서 쓴
이미지 증강을 LeRobot 데이터셋 영상에 적용하는 GUI입니다. 데이터셋을 불러와 증강 방법과 값을 고르고, 원본과 증강 결과를 나란히 미리 본 뒤,
증강된 영상을 새 데이터셋으로 저장합니다.

디자인과 데이터 처리는 [subtask_labeling_gui](https://github.com/Seungtae451/subtask_labeling_gui)(LeRobot v2.1/v3 읽기, 로컬 브라우저 앱, 다크 테마 3단 레이아웃),
설치 방식은 [Supermimic_GUI](https://github.com/Seungtae451/Supermimic_GUI)(`scripts/setup.sh`, 막힌 네트워크용 휠 동봉)를 따랐습니다.

**처음 쓰는 분은 [사용자 매뉴얼](docs/MANUAL.md)을 보세요** (설치, 원격 서버에서 쓰기, 증강 방법별 설명, 문제 해결).

![screen](docs/screen.png)

## 설치 (Linux)

```bash
git clone https://github.com/Seungtae451/Image_Augmentation_GUI.git
cd Image_Augmentation_GUI
bash scripts/setup.sh
```

필요한 패키지는 numpy, PyAV(영상 디코딩/인코딩, FFmpeg 포함), pyarrow 세 개뿐이며, **Linux x86_64 + Python 3.12용 휠이 저장소의 `wheels/`에 들어 있어
PyPI에 접속하지 않고 설치됩니다** (SHA256 확인). 환경 도구 uv도 `wheels/tools/`에 들어 있습니다. ffmpeg와 시스템 CUDA는 필요 없습니다.

**GPU 사용 (선택)**: NVIDIA GPU가 있으면 `setup.sh`가 `.venv` 안에 PyTorch를 설치해 증강을 GPU에서 계산합니다 (저장이 훨씬 빨라짐).
드라이버 580 미만이면 `torch==2.10.0`(CUDA 12.8), 이상이면 최신 torch(CUDA 13)를 PyPI(또는 `PYPI_MIRROR`)에서 받습니다 (약 3 GB, 이것만 인터넷 필요).
GPU가 없거나 설치가 실패해도 CPU로 동작합니다. `SKIP_TORCH=1`로 생략, `AUG_CUDA=cu12|cu13`으로 강제. 화면 위쪽의 계산 장치 선택이나 `--device cpu|cuda:0`으로 바꿉니다.

**객체 색/무늬 바꾸기 (선택, GPU)**: 논문이 시뮬레이터에서 한 옷감 색(LAB)·텍스처 교체를 녹화 영상에서 근사합니다.
SAM 2.1로 물체(옷감 등)를 에피소드 전체에서 추적해 마스크를 만들고 (텍스트 `cloth` 또는 화면 클릭), 마스크 안에서만 색/무늬를 바꿉니다.
GPU PC에서 `setup.sh`가 패키지(torchvision, transformers, pillow)를 설치하고, 모델은 `bash scripts/download_models.sh`로 한 번 받습니다
(Hugging Face가 막혔으면 `HF_ENDPOINT=<미러>` 또는 다른 PC에서 받은 `models/` 폴더를 복사). 자세한 사용법은 [매뉴얼 16장](docs/MANUAL.md#16-객체-색무늬-바꾸기-sam-2-마스크).

`setup.sh`가 하는 일: 휠 SHA256 확인 → uv 준비 (없으면 `wheels/tools/`에서 풀기) → Python 3.12 찾기 → `.venv` 생성 → `wheels/`에서 오프라인 설치 → (GPU가 있으면) PyTorch → 자체 테스트.

### 설치 문제 해결 (회사/연구실 네트워크)
- **Python 3.12가 없고 다운로드도 막힌 경우** (uv는 Python을 인터넷에서 받음): `sudo apt-get install -y python3.12` (Ubuntu 24.04 기본 포함,
  22.04는 deadsnakes PPA), 또는 `UV_PYTHON_INSTALL_MIRROR=<미러> bash scripts/setup.sh`.
- **다른 Python(3.10 이상)을 쓰고 싶을 때**: `PYTHON=/usr/bin/python3 bash scripts/setup.sh`. 이 경우와 x86_64가 아닌 PC(Jetson 등)는 패키지를 PyPI에서 받습니다.
  사내 미러: `PYPI_MIRROR=https://<미러주소>/.../simple`, 사내 인증서: `SSL_CERT_FILE=/path/to/ca-bundle.pem`.
- **`wheels/ is incomplete`**: 클론이 중간에 끊긴 경우입니다. `git pull` 후 다시 실행하세요.
- ROS/conda의 `PYTHONPATH`는 설치와 실행 때 무시합니다.

## 실행

```bash
bash scripts/run_gui.sh                              # 브라우저에서 http://127.0.0.1:7862/ 이 열립니다
bash scripts/run_gui.sh --dataset /data/fold_dataset # 데이터셋을 바로 불러오기
```
원격 서버라면 내 PC에서 `ssh -N -L 7862:127.0.0.1:7862 <사용자>@<서버>` 후 내 브라우저로 `http://localhost:7862/`를 엽니다 ([매뉴얼 3.2](docs/MANUAL.md#32-원격-서버에서-실행하고-내-pc-에서-보기)). 서버는 127.0.0.1에만 열리고 인터넷에 접속하지 않습니다.

## 사용법

1. **불러오기**: LeRobot 데이터셋 폴더(`meta/info.json`이 있는 폴더) 경로를 넣습니다. v2.1(에피소드마다 mp4)과 v3(여러 에피소드가 한 mp4) 모두 됩니다.
   영상 코덱은 AV1/H.264/HEVC 모두 읽습니다 (브라우저 지원과 무관, 서버에서 디코딩).
2. **프리셋**: 논문 공식 코드의 값입니다.
   - **Sim 기본**: `TrainAugmentationConfig` 기본값. 시뮬레이션 라운드 학습에서 항상 켜 둔 가벼운 증강 (색상 지터, 블러, Top 카메라 crop/회전).
   - **Real 강하게**: `configs/train_real_bc.yaml`. sim-to-real 라운드의 "매우 강한" 증강 (카메라별 색상, 감마, 게인, 블러, 노이즈, 모든 카메라 crop/회전/줌/이동, cutout, 카메라 드롭아웃).
3. **랜덤 방식**
   - **에피소드마다 고정** (기본): 에피소드·카메라마다 한 번 뽑아 영상 전체에 같은 증강을 줍니다. 영상이 흔들리지 않아 "다른 카메라/조명으로 찍은 영상" 같은 결과.
   - **프레임마다**: 학습 때처럼 매 프레임 새로 뽑습니다 (영상은 깜빡입니다). 센서 노이즈는 두 방식 모두 매 프레임 새로 뽑습니다.
   - **seed**: 같은 seed면 항상 같은 결과. **미리보기 aug_0N**은 저장될 N번째 변형과 정확히 같은 화면입니다.
   - **Top 카메라**: crop/회전(옵션으로 전체 카메라)과 모션 블러는 Top 카메라에만, 카메라 드롭아웃은 Top이 아닌 카메라에만 적용됩니다 (논문 코드 규칙). 이름에 top/head 등이 있는 카메라를 자동으로 고릅니다.
4. **증강 방법**: 각 그룹 제목을 눌러 켜고 끄고, 슬라이더나 숫자로 값을 바꿉니다. 미리보기가 바로 바뀝니다. 아래 표 참고.
5. **재생**: 아래 막대로 프레임 이동, ▶ 또는 Space로 재생, ←/→ 한 프레임 (Shift: 10프레임).
6. **증강 영상 저장**: 출력 폴더, 변형 개수, 코덱(기본: 원본과 같게, AV1이면 SVT-AV1), 화질(CRF), 동시 작업 수를 정하고 저장합니다.
   - 결과: `출력 폴더/aug_00`, `aug_01`, … 각각 **완전한 LeRobot 데이터셋**입니다. `meta/`, `data/`는 그대로 복사하고 영상만 증강해 다시 인코딩합니다
     (프레임 수와 타임스탬프 동일, GOP 2). 사용한 설정은 `meta/augmentation.json`에 기록됩니다.
   - 원본과 합쳐 학습하려면 LeRobot의 데이터셋 병합 도구(`lerobot-edit-dataset`의 merge)를 쓰거나 여러 데이터셋을 함께 로드하세요.
   - **설정 JSON 저장/불러오기**로 같은 설정을 다시 쓰거나 명령줄 저장에 넘길 수 있습니다.

### 증강 방법 (논문 코드와 같은 순서)

| 순서 | 방법 | 대상 | 값 (Real 프리셋) |
|---|---|---|---|
| 0 | 객체 색 / 무늬 바꾸기 (SAM 2 마스크 안만) | 마스크가 있는 카메라 | (꺼짐) |
| 1 | Crop + 회전 | Top (옵션: 전체) | crop 0.92, ±3° |
| 2 | 줌 + 이동 | 전체 | 줌 ±5%, 이동 ±10px |
| 3 | 색상 지터 (밝기/대비/채도/색조), 확률 0.5 | 전체 (카메라별 따로) | 0.25 / 0.30 / 0.30 / 0.03 |
| 3 | 가우시안 블러 | 전체 | σ 0.8, 확률 0.3 |
| 4 | 감마 | 전체 | γ ∈ [0.9, 1.1] |
| 5 | 채널별 게인 (색온도) | 전체 | ×[0.9, 1.1] |
| 6 | 센서 노이즈 | 전체 | σ 0.012 (≈3/255) |
| 7 | 모션 블러 | Top | (Real 프리셋은 꺼짐) |
| 8 | JPEG 근사 (해상도 왕복) | 전체 | (꺼짐) |
| 9 | Cutout (회색 사각형) | 전체 | 확률 0.3, 최대 면적 10% |
| 10 | 카메라 드롭아웃 (화면 전체 회색) | Top 제외 | 확률 0.05 |

픽셀 단위 값(이동 px, 블러 σ, 모션 블러 길이)은 논문 모델 입력인 **224px 기준**이며, 영상 해상도에 맞춰 자동으로 늘립니다 (640x480이면 ×2.86).
그래서 원본 해상도에서도 학습 때와 같은 정도로 보입니다.

### 포함하지 않은 것
- 시뮬레이터 안에서 하는 조명/카메라 위치, 테이블 텍스처 증강은 시뮬레이션을 다시 렌더링해야 해서 녹화된 영상에는 적용할 수 없습니다.
  옷감 색/텍스처는 위의 객체 색/무늬 바꾸기로 근사합니다 (무늬가 옷감 주름을 따라 접히지는 않음). 물체 모양은 바꾸지 않습니다.
- 상태(state) 노이즈/드롭아웃, 캘리브레이션 스케일 노이즈는 이미지가 아니라 학습 코드에서 적용하는 것이라 넣지 않았습니다.
- `meta/stats.json`과 에피소드별 이미지 통계는 원본 값을 그대로 둡니다 (LeRobot 정책은 보통 이미지 정규화에 ImageNet 통계나 고정값을 씁니다).

## 명령줄로 저장 (GUI 없이)

```bash
.venv/bin/python image_aug_gui/image_aug_gui.py --export --dataset /data/fold_dataset \
  --config real --variants 3 --out /data/fold_dataset_aug --workers 8
# --config: off / sim / real 또는 GUI에서 저장한 augmentation_config.json
# --codec same|h264|av1|hevc  --crf 30  --top-camera observation.images.top  --overwrite
```

## 폴더 구조

```
Image_Augmentation_GUI/
├── image_aug_gui/
│   ├── image_aug_gui.py   # 서버 (127.0.0.1:7862), 명령줄 저장
│   ├── page.html          # 화면
│   ├── augment.py         # 증강 (numpy, 논문 코드 observation.py와 같은 연산/순서)
│   ├── augment_torch.py   # 같은 증강의 GPU(PyTorch) 버전 (같은 랜덤 값, 결과 차이 ±1 단계)
│   ├── dataset.py         # LeRobot v2.1/v3 읽기, 미리보기 디코딩, 저장 (멀티프로세스)
│   ├── objects.py         # 객체 마스크: SAM 2.1 추적, Grounding DINO 텍스트 검출, 마스크 저장
│   └── selftest.py        # 가짜 v2.1/v3 데이터셋으로 전체 동작 확인 (setup.sh가 실행)
├── wheels/                # numpy, av, pyarrow (cp312, x86_64) + tools/uv, SHA256SUMS
├── scripts/setup.sh, run_gui.sh, download_models.sh
├── models/                # (다운로드) sam2.1-hiera-small, grounding-dino-tiny — git에는 없음
├── requirements.txt
└── DESIGN.md
```

## 성능
640x480 한 프레임: 디코딩 약 3 ms, 증강 CPU 약 60~90 ms (코어 1개), 인코딩 H.264 약 5 ms / AV1 약 13 ms. CPU 저장 시간의 80~90%가 증강입니다.
GPU를 쓰면 증강이 몇 ms로 줄어 디코딩·인코딩이 속도를 정합니다. CPU 4코어에서는 640x480 3카메라 약 27 fps였습니다.
저장은 영상 파일 단위로 프로세스를 나누고, 파일이 적으면(v3) 파일 안에서 스레드로 나눕니다.
