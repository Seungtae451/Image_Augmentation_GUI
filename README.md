# Image Augmentation GUI

> [!TIP]
> **🤖 AI로 바로 설치하기 — [AGENTS.md](AGENTS.md) 지원**
> Claude Code 같은 AI 코딩 에이전트에 아래 한 줄만 붙여 넣으세요. AI가 [AGENTS.md](AGENTS.md)를 읽고 환경(내 PC / 원격 서버 / GPU 유무 / 회사 네트워크)을 판단해 설치·자체 테스트·실행까지 스스로 합니다.
>
> ```
> https://github.com/Seungtae451/Image_Augmentation_GUI/blob/main/AGENTS.md 읽고 그대로 따라서 설치하고 실행해 줘
> ```

**로봇 데이터셋 영상에서 물체를 찾아(객체 검출) 에피소드 전체를 추적하고, 그 물체만 색·무늬를 바꾸거나 화면 전체에 학습용 증강을 입혀, 새 LeRobot 데이터셋으로 저장해 주는 브라우저 GUI입니다.**

> "녹화한 폴딩 데이터의 옷감이 전부 파란색이야. 옷감 색만 바꾼 데이터를 더 만들고 싶어."
>
> → 데이터셋을 불러와 **찾을 물체**에 `cloth`를 넣고 **전체 에피소드**를 누르면, 모든 영상에서 옷감이 검출·추적되어 마스크가 생깁니다.
> **객체 색 바꾸기 / 객체 무늬 바꾸기**를 켜고 변형 3개로 저장하면, 옷감만 다른 색·무늬인 `aug_00`, `aug_01`, `aug_02`가 생깁니다.
> 각각 바로 학습에 넣을 수 있는 완전한 LeRobot 데이터셋입니다.

![Linux x86_64](https://img.shields.io/badge/Linux-x86__64-333) ![Python 3.12](https://img.shields.io/badge/Python-3.12-3776ab) ![offline install](https://img.shields.io/badge/install-offline-2ea44f) ![GPU optional](https://img.shields.io/badge/GPU-optional-76b900) ![LeRobot v2.1 / v3](https://img.shields.io/badge/LeRobot-v2.1_%7C_v3-ffcc4d)

![objects](docs/objects.png)

<sub>왼쪽이 원본(분홍 = 검출·추적된 물체 마스크), 오른쪽이 결과. 마스크 안의 물체만 색/무늬가 바뀌고, 주름과 그림자는 그대로 남습니다.</sub>

---

## 객체 검출로 물체만 바꾸기

논문(Learning to Fold)은 시뮬레이터에서 옷감의 색과 텍스처를 바꿔 학습했습니다. 이미 녹화한 실제 영상에서도 같은 효과를 내려면
**물체가 어디 있는지** 프레임마다 알아야 합니다. 이 GUI는 그 과정을 버튼 몇 개로 합니다.

```
 "cloth" (텍스트)                        원본 화면 클릭 (초록 = 물체, Shift+클릭 빨강 = 제외)
      │                                         │
      ▼                                         │
 Grounding DINO: 물체 상자 검출 ─────────────────┤
 (첫 프레임, 없으면 영상 중간 프레임들에서)          ▼
                              SAM 2.1: 그 프레임에서 앞뒤로 추적 → 프레임마다 마스크
                                                │
                                                ▼
              <데이터셋>_masks/<카메라>/episode_000000.npz  (원본은 그대로)
                                                │
                                                ▼
           저장할 때 마스크 안에서만 색(LAB) / 무늬(줄·체크·점) 변경 → 나머지 증강 → aug_NN
```

1. **검출**: 오른쪽 **객체 마스크 (SAM 2)** 패널에서 카메라를 고르고 **찾을 물체**에 영어 단어(`cloth`, `towel`, `blue cloth` …)를 넣습니다.
   **이 에피소드**로 먼저 확인하고, 잘 되면 **전체 에피소드**로 한 번에 만듭니다.
2. **확인·수정**: 원본 화면에 마스크가 분홍색으로 겹쳐 보입니다. 재생하며 물체를 잘 따라가는지 보고, 틀린 영상만 **클릭으로 지정**해서 다시 추적합니다.
3. **바꾸기**: **객체 색 바꾸기**(색상 회전, 채도, 밝기, 색 덧칠)와 **객체 무늬 바꾸기**를 켜고 미리보기로 결과를 봅니다. 같은 물체는 모든 카메라에서 같은 색이 됩니다.
4. **저장**: 마스크가 있는 에피소드·카메라에만 적용되고, 나머지 화면 증강(조명, 블러, 노이즈 …)은 평소처럼 함께 들어갑니다.

필요한 것: NVIDIA GPU(CPU로도 되지만 프레임당 수 초), `setup.sh`가 설치하는 패키지, 그리고 `bash scripts/download_models.sh`로 한 번 받는 모델
(SAM 2.1 small ≈ 180 MB, Grounding DINO tiny ≈ 690 MB). 검출 모델 없이도 **클릭으로 지정**은 됩니다. 자세한 사용법은 [매뉴얼 16장](docs/MANUAL.md#16-객체-검출과-색무늬-바꾸기-sam-2-마스크).

## 이런 분께 필요합니다

- 녹화한 **LeRobot 데이터셋**(v2.1 / v3)을 증강해서 학습 데이터를 늘리고 싶은 분
- 시뮬레이션에서 학습한 정책을 **실제 로봇에 옮길 때(sim-to-real)** 조명·색감·카메라 흔들림에 강하게 만들고 싶은 분
- 녹화 영상 속 **특정 물체(옷감 등)만** 색·무늬를 바꿔 물체 외형에 강한 정책을 만들고 싶은 분
- 증강 값을 숫자로만 정하지 않고 **눈으로 보면서** 고르고 싶은 분
- 논문 **Learning to Fold** (LeHome Challenge 2026 수상, [논문](https://arxiv.org/abs/2606.27163), [공식 코드](https://github.com/IliaLarchenko/lehome_solution))과 **같은 증강**을 쓰고 싶은 분
- 인터넷이 막힌 **회사·연구실 GPU 서버**에서 `git clone` 한 번으로 쓰고 싶은 분

## 무엇을 해 주나요

| | |
|---|---|
| 🔎 **객체 검출 + 추적 → 물체만 색/무늬 변경** | 텍스트(`cloth`) 한 단어나 화면 클릭으로 물체를 찾고(Grounding DINO), SAM 2.1로 에피소드 전체를 추적해 프레임마다 마스크를 만듭니다. 마스크 안에서만 색/무늬를 바꾸고 주름·그림자는 유지합니다. 논문이 시뮬레이터에서 한 옷감 색·텍스처 교체를 녹화 영상에서 근사합니다. |
| 👀 **원본과 결과를 나란히 미리보기** | 카메라별로 원본과 증강 결과를 같이 보여 주고, 값을 바꾸면 바로 다시 그립니다. 재생(Space), 프레임 이동(←/→)도 됩니다. |
| 🎛️ **논문 그대로의 증강 11가지 + 객체 색/무늬** | Crop+회전, 줌+이동, 색상 지터, 블러, 감마, 채널 게인, 센서 노이즈, 모션 블러, JPEG 근사, Cutout, 카메라 드롭아웃. 논문 코드와 같은 순서로 적용합니다. |
| 📦 **프리셋 두 개** | **Sim 기본**(가벼운 상시 증강)과 **Real 강하게**(sim-to-real용 강한 증강). 공식 코드의 설정값을 그대로 옮겼습니다. |
| 🎬 **흔들리지 않는 영상** | 기본은 에피소드마다 증강을 한 번 뽑아 영상 전체에 같게 적용합니다. "다른 카메라로 찍은 영상"처럼 자연스럽습니다. 학습 때처럼 프레임마다 뽑을 수도 있습니다. |
| 🎯 **미리보기 = 저장 결과** | 같은 seed면 항상 같은 결과이고, 미리보기의 `aug_0N`은 저장될 N번째 변형과 정확히 같은 화면입니다. |
| 💾 **바로 학습에 쓰는 결과물** | `meta/`, `data/`는 그대로 복사하고 영상만 증강해 다시 인코딩합니다(프레임 수·타임스탬프 동일). 쓴 설정은 `meta/augmentation.json`에 남습니다. |
| ⚡ **GPU가 있으면 GPU로** | NVIDIA GPU가 있으면 PyTorch로 증강을 계산해 저장이 훨씬 빨라집니다. 없으면 CPU로 같은 결과를 냅니다. |
| 🔌 **인터넷 없이 설치** | 필요한 패키지(numpy, PyAV, pyarrow)와 설치 도구(uv)가 리포에 들어 있어 PyPI 없이 설치됩니다. ffmpeg·시스템 CUDA도 필요 없습니다. |
| 🔒 **내 컴퓨터 안에서만** | `127.0.0.1`에서만 열리고 실행 중에는 외부로 요청을 보내지 않습니다. 원격 서버는 `ssh -L` 한 줄로 내 PC 브라우저에서 씁니다. |

## 이렇게 씁니다 (화면 전체 증강)

![screen](docs/screen.png)

1. **불러오기**: LeRobot 데이터셋 폴더(`meta/info.json`이 있는 폴더) 경로를 넣습니다. AV1 / H.264 / HEVC 영상 모두 읽습니다.
2. **프리셋 고르기**: `Sim 기본` 또는 `Real 강하게`에서 시작합니다.
3. **값 다듬기**: 증강 그룹 제목을 눌러 켜고 끄고, 슬라이더로 세기를 바꿉니다. 미리보기가 바로 바뀝니다.
4. **저장**: 출력 폴더, 변형 개수, 코덱, 화질(CRF), 동시 작업 수를 정하고 저장합니다.
5. **학습에 쓰기**: `출력 폴더/aug_00`, `aug_01`, … 를 원본과 함께 로드하거나 LeRobot 병합 도구(`lerobot-edit-dataset`의 merge)로 합칩니다.

같은 설정을 다시 쓰려면 **설정 JSON 저장**을 누르세요. 그 파일을 명령줄 저장에도 그대로 넘길 수 있습니다.

### 사용 예시

**GUI 없이 한 번에 저장** (서버에서 여러 데이터셋을 돌릴 때):

```bash
.venv/bin/python image_aug_gui/image_aug_gui.py --export --dataset /data/fold_dataset \
  --config real --variants 3 --out /data/fold_dataset_aug --workers 8
# --config: off / sim / real 또는 GUI에서 저장한 augmentation_config.json
# --codec same|h264|av1|hevc  --crf 30  --top-camera observation.images.top  --device cpu|cuda:0  --overwrite
```

**데이터셋을 연 채로 GUI 시작**:

```bash
bash scripts/run_gui.sh --dataset /data/fold_dataset
```

## 빠른 시작

**가장 쉬운 방법: AI에게 맡기기.** Claude Code에 아래 한 줄을 붙여 넣으면 [AGENTS.md](AGENTS.md)를 읽고 설치부터 실행까지 합니다.

```
https://github.com/Seungtae451/Image_Augmentation_GUI/blob/main/AGENTS.md 읽고 그대로 따라서 설치하고 실행해 줘
```

직접 하려면 (Linux x86_64):

```bash
git clone https://github.com/Seungtae451/Image_Augmentation_GUI.git
cd Image_Augmentation_GUI
bash scripts/setup.sh        # 한 번만. 여러 번 실행해도 안전합니다. 마지막에 "selftest passed"가 나오면 성공
bash scripts/download_models.sh   # GPU PC에서 객체 검출을 쓸 때만, 한 번
bash scripts/run_gui.sh      # 브라우저에서 http://127.0.0.1:7862/ 이 열립니다
```

- **원격 서버라면**: 내 PC에서 `ssh -N -L 7862:127.0.0.1:7862 <사용자>@<서버>`를 켜 두고 내 브라우저로 `http://localhost:7862/`를 엽니다.
- **업데이트**: `git pull && bash scripts/setup.sh`
- **GPU**: NVIDIA 드라이버가 있으면 `setup.sh`가 `.venv` 안에만 PyTorch를 설치합니다(약 3 GB, 이것만 PyPI나 사내 미러 필요). 실패해도 CPU로 동작합니다. 건너뛰려면 `SKIP_TORCH=1`.
- **객체 검출 (GPU)**: GPU PC에서 `setup.sh`가 패키지를 함께 설치합니다. 모델은 `bash scripts/download_models.sh`로 한 번 받습니다
  (Hugging Face가 막혔으면 `HF_ENDPOINT=<미러>` 또는 다른 PC에서 받은 `models/` 폴더 복사, [매뉴얼 2.6](docs/MANUAL.md#26-객체-마스크-모델-선택)). 사용법은 [매뉴얼 16장](docs/MANUAL.md#16-객체-검출과-색무늬-바꾸기-sam-2-마스크).
- **회사 네트워크**: Python 3.12가 없고 다운로드도 막혔다면 `sudo apt-get install -y python3.12`, 사내 미러는 `PYPI_MIRROR=...`, 사내 인증서는 `SSL_CERT_FILE=...`. 자세한 건 [매뉴얼 2.4](docs/MANUAL.md#24-회사-네트워크에서-설치할-때).
  `download_models.sh`는 사내 인증서(CA)를 자동으로 찾아 쓰고 Xet 없이 일반 HTTPS로 받습니다. 그래도 실패하면 출력된 인증서 발급자를 보고 `SSL_CERT_FILE=<CA 파일>`을 지정하세요 ([매뉴얼 14장](docs/MANUAL.md#14-문제-해결)).

## 증강 방법 (논문 코드와 같은 순서)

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

픽셀 단위 값(이동 px, 블러 σ, 모션 블러 길이)은 논문 모델 입력인 **224px 기준**이고 영상 해상도에 맞춰 자동으로 늘립니다(640x480이면 ×2.86).
Top 카메라는 이름에 top/head 등이 있는 카메라를 자동으로 고르며, 화면이나 `--top-camera`로 바꿀 수 있습니다.

**하지 않는 것**: 시뮬레이터 안에서 하는 조명·카메라 위치 증강은 다시 렌더링해야 해서 녹화 영상에는 적용할 수 없습니다.
옷감 색/텍스처는 위의 객체 색/무늬 바꾸기로 근사합니다(무늬가 주름을 따라 접히지는 않음). 물체 모양은 바꾸지 않습니다.
상태(state) 노이즈 같은 이미지가 아닌 증강도 넣지 않았습니다. `meta/stats.json`은 원본 값을 그대로 둡니다.

## 속도

640x480 한 프레임 기준 디코딩 약 3 ms, 증강 CPU 약 60~90 ms(코어 1개), 인코딩 H.264 약 5 ms / AV1 약 13 ms.
CPU 4코어에서 640x480 3카메라 약 27 fps였고, GPU를 쓰면 증강이 몇 ms로 줄어 디코딩·인코딩이 속도를 정합니다.
동시 작업 수 정하는 법은 [매뉴얼 9.1](docs/MANUAL.md#91-동시-작업-수-정하기).

## 지원 환경

- **OS**: Linux x86_64 (Ubuntu 22.04 / 24.04). 다른 아키텍처(Jetson 등)나 다른 Python(3.10+)은 패키지를 PyPI / 사내 미러에서 받도록 자동 전환됩니다.
- **필요한 것**: `git`, `bash`, Python 3.12(없으면 setup이 받아 옴). GPU·ffmpeg·시스템 CUDA는 선택 또는 불필요.
- **데이터**: LeRobot v2.1(에피소드마다 mp4), v3(여러 에피소드가 한 mp4). 영상 코덱 AV1 / H.264 / HEVC.

## 문서

| 문서 | 내용 |
|---|---|
| [사용자 매뉴얼](docs/MANUAL.md) | 설치, 원격 서버에서 쓰기, 화면 구성, **객체 검출과 색/무늬 바꾸기(16장)**, 증강별 설명, 저장 결과 형식, 문제 해결, FAQ |
| [AGENTS.md](AGENTS.md) | AI 에이전트가 혼자 설치·확인·실행할 수 있는 단계별 지침 |
| [DESIGN.md](DESIGN.md) | 논문 코드와의 대응, 설계 결정, 남은 위험 (기여하려는 분용) |

<details>
<summary>폴더 구조</summary>

```
Image_Augmentation_GUI/
├── image_aug_gui/
│   ├── image_aug_gui.py   # 서버 (127.0.0.1:7862), 명령줄 저장
│   ├── page.html          # 화면
│   ├── augment.py         # 증강 (numpy, 논문 코드와 같은 연산/순서)
│   ├── augment_torch.py   # 같은 증강의 GPU(PyTorch) 버전
│   ├── dataset.py         # LeRobot v2.1/v3 읽기, 미리보기 디코딩, 저장
│   ├── objects.py         # 객체 마스크: SAM 2.1 추적, Grounding DINO 텍스트 검출, 마스크 저장
│   └── selftest.py        # 가짜 데이터셋으로 전체 동작 확인 (setup.sh가 실행)
├── wheels/                # numpy, av, pyarrow (cp312, x86_64) + tools/uv, SHA256SUMS
├── scripts/setup.sh, run_gui.sh, download_models.sh
├── models/                # (download_models.sh로 받음) SAM 2.1, Grounding DINO — git에는 없음
├── docs/MANUAL.md, screen.png, objects.png
├── AGENTS.md
└── DESIGN.md
```

</details>

## 관련 프로젝트

- [subtask_labeling_gui](https://github.com/Seungtae451/subtask_labeling_gui): LeRobot 데이터셋 영상을 보면서 구간(subtask)을 나누는 라벨링 GUI. 같은 화면 구성과 데이터셋 읽기를 씁니다.
- [Supermimic_GUI](https://github.com/Seungtae451/Supermimic_GUI): 같은 오프라인 설치 방식을 쓰는 학습 파이프라인 GUI.
