# Kaldi 음성 인식 실습 · 셸 기초부터 디코딩 그래프까지

[English](README.md)

LibriSpeech 낭독 음성으로 데이터 준비, 언어 모델, 음향 특징 추출을 실습합니다. 세 가지 음향 모델을 학습하고 결정 트리와 가우시안 혼합 분포를 비교한 뒤, 직접 추출한 MFCC로 음소 사례 연구를 설계합니다.

원본 Kaldi INSTRUCTIONAL 강의는 Michael Capizzi가 만들었습니다. 이 한·영 Rust판은 Seongjin Park이 번역·재구성한 한국어 강의의 단원 순서를 따릅니다. [원본 강의](https://github.com/michaelcapizzi/kaldi/tree/7f7c87e1f3139aecfeeda4483e1defb27be64200/egs/INSTRUCTIONAL) · [기존 한국어판](https://github.com/seongjinpark-88/kaldi/tree/7454ef603b683e52b7feb413c0211040b8fa3544/egs/INSTRUCTIONAL) · [출처 고지](NOTICE.md)

## 시작하기

Python 3.12 환경에서 Apple Silicon Mac 또는 glibc 2.28 이상인 x86-64 Linux(예: Ubuntu 24.04)를 사용하세요. Git과 uv가 필요합니다. 아래 명령으로 저장소를 내려받으면 실습에 쓰는 음성 네 개와 전사도 함께 받습니다.

```sh
git clone https://github.com/byseon/kaldi-rust-instruction.git
cd kaldi-rust-instruction
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/jupyter lab
```

열린 JupyterLab에서 `notebooks/ko/`의 0.0부터 순서대로 진행하세요. 노트북을 열 때마다 **Run → Run All Cells**로 실행할 수 있습니다. 두 언어판은 같은 파일명과 단원 번호를 사용합니다. 산출물은 저장소의 `work/`에 생성됩니다. 설치 후 모든 수업을 오프라인으로 진행할 수 있습니다.

## 강의 목차

- [0.0 · 셸 기초](notebooks/ko/0.0-shell-basics.ipynb)
- [0.1 · Rust 도구 실행 확인](notebooks/ko/0.1-check-installation.ipynb)
- [1.1 · LibriSpeech 녹음 준비](notebooks/ko/1.1-prepare-librispeech.ipynb)
- [1.2 · 필수 파일 살펴보기](notebooks/ko/1.2-required-files.ipynb)
- [1.3 · 언어 모델 만들기](notebooks/ko/1.3-build-language-model.ipynb)
- [1.4 · 확률과 백오프 살펴보기](notebooks/ko/1.4-inspect-language-model.ipynb)
- [1.HW · 언어 모델 비교 과제](notebooks/ko/1.HW-language-model-assignment.ipynb)
- [2.0 · 레시피 설정 읽기](notebooks/ko/2.0-recipe-configuration.ipynb)
- [2.1 · Kaldi 데이터 디렉터리 만들기](notebooks/ko/2.1-prepare-data.ipynb)
- [2.2 · 데이터 디렉터리 살펴보기](notebooks/ko/2.2-inspect-data.ipynb)
- [2.3 · MFCC 추출하기](notebooks/ko/2.3-extract-mfcc.ipynb)
- [2.4 · MFCC 아카이브 살펴보기](notebooks/ko/2.4-inspect-archives.ipynb)
- [2.5 · MFCC 읽기와 시각화](notebooks/ko/2.5-examine-mfcc.ipynb)
- [2.6 · 음향 모델 학습 설정하기](notebooks/ko/2.6-acoustic-configuration.ipynb)
- [2.7 · 모노폰 GMM-HMM 학습하기](notebooks/ko/2.7-train-monophones.ipynb)
- [2.8 · 델타 특징으로 트라이폰 학습하기](notebooks/ko/2.8-train-delta-triphones.ipynb)
- [2.9 · LDA와 MLLT로 트라이폰 학습하기](notebooks/ko/2.9-train-lda-mllt.ipynb)
- [2.10 · 학습 실험 디렉터리 살펴보기](notebooks/ko/2.10-inspect-experiments.ipynb)
- [2.11 · 결정 트리와 음향 모델 분석하기](notebooks/ko/2.11-analyze-acoustic-models.ipynb)
- [2.HW · 과제 · MFCC 사례 연구](notebooks/ko/2.HW-mfcc-case-study.ipynb)
- [3.1 · ARPA 언어 모델로 G.fst 만들기](notebooks/ko/3.1-build-grammar.ipynb)
- [3.2 · G.fst에서 경로와 확률 읽기](notebooks/ko/3.2-inspect-grammar.ipynb)
- [3.3 · 모노폰 단어 탐색 그래프 만들기](notebooks/ko/3.3-compile-monophone-hclg.ipynb)
- [3.4 · 델타 트라이폰 그래프 만들기](notebooks/ko/3.4-compile-triphone-hclg.ipynb)
- [3.5 · LDA+MLLT 트라이폰 그래프 만들기](notebooks/ko/3.5-compile-lda-mllt-hclg.ipynb)
- [3.6 · HCLG.fst 구조와 세 모델 비교하기](notebooks/ko/3.6-analyze-hclg.ipynb)

## 바로 MFCC 실습을 열려면

저장소 루트에서 아래 명령을 실행하고 2.5를 여세요. 같은 레시피로 음성을 변환하고 학습·평가 표, 특징 아카이브, CMVN 통계를 만듭니다.

```sh
.venv/bin/python recipes/course.py all
```

## 음향 모델 실습부터 시작하려면

위의 데이터 준비 명령을 실행한 뒤 2.6부터 순서대로 여세요. 2.10과 2.11의 분석에 바로 쓸 모델이 필요하면 아래 명령으로 세 학습 단계를 차례로 실행하세요. 두 학습 발화에 맞춰 음소마다 방출 상태를 하나 두며, 참조 정렬에서 가져온 음소 순서로 학습 그래프를 만듭니다. 균등 정렬로 시작해 모델이 프레임 경계를 다시 추정합니다.

```sh
.venv/bin/python -m recipes.acoustic all
```

## 디코딩 그래프 실습부터 시작하려면

새로 클론한 저장소에서 3.1부터 시작하려면 위의 데이터 준비와 음향 모델 학습 명령을 먼저 실행하세요. 3.1~3.6에서 동물 예문 문법과 세 모델의 단어 탐색 그래프를 만듭니다. 3.6 분석에 필요한 그래프를 한 번에 준비하려면 아래 명령을 사용하세요. 음성용 문법에는 학습 전사 두 개를 사용하며, 같은 두 발화로 디코딩 경로를 확인합니다.

```sh
.venv/bin/python -m recipes.graphs all
```

## 강의 범위와 출처

원본 강의 0.0~3.6의 순서와 1.HW·2.HW를 유지한 소규모 실습판입니다. 대용량 말뭉치 대신 dev-clean과 test-clean에서 두 발화씩 사용합니다. 원본 IRSTLM 실습은 읽어볼 수 있는 Python 추정기와 Rust `arpa2fst`로 옮겼습니다. `kaldi-rust`가 MFCC, 아카이브 입출력 및 CMVN 통계를 처리합니다. 2.5의 음소 레이블은 원본 수업의 참조 정렬입니다. 음성 및 교재 출처와 이용 조건은 [자료 고지](NOTICE.md)에 있습니다.
