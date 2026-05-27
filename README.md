# 🧠 Deep Learning Study 2024 (DL2024_1)

딥러닝 핵심 아키텍처를 논문 수준에서 직접 구현하고,  
생성 모델 4종의 원리와 한계를 비교 실험한 심화 스터디입니다.

---

## 📁 디렉토리 구조

```
DL2024_1/
├── DL0501/      # Autoencoder / Denoising Autoencoder
├── DL0508/      # VAE (Variational AutoEncoder)
├── DL0522/      # GAN (Generative Adversarial Network)
├── DL0529/      # Transformer (한국어 챗봇)
├── DL0605/      # Diffusion / Stable Diffusion v1.4
└── DLab/        # 실험 보조 유틸리티 (시각화 등)
```

---

## 🛠 구현 내용

### 1. Transformer — 한국어 seq2seq 챗봇

`Attention is All You Need` 논문 수식을 코드로 직접 구현

| 구성 요소 | 구현 내용 |
|---|---|
| `PositionalEncoding` | 사인/코사인 함수 기반 위치 정보 인코딩 |
| `scaled_dot_product_attention` | Q·K^T 행렬 연산 + √dk 스케일링 + 마스킹 |
| `MultiHeadAttention` | 병렬 어텐션 헤드 split & concat |
| `EncoderLayer / DecoderLayer` | Self-Attention + Cross-Attention + FFN + LayerNorm |
| `CustomSchedule` | Warmup 기반 학습률 스케줄러 (NaN Loss 방지) |

- **데이터**: 한국어 챗봇 데이터셋 (`ChatBotData.csv`)
- **모델 규모**: vocab_size=9,000 / d_model=128 / num_heads=4 / num_layers=4
- **태스크**: seq2seq 한국어 대화 생성

```python
def scaled_dot_product_attention(query, key, value, mask):
    matmul_qk = tf.matmul(query, key, transpose_b=True)
    depth = tf.cast(tf.shape(key)[-1], tf.float32)
    logits = matmul_qk / tf.math.sqrt(depth)
    if mask is not None:
        logits += (mask * -1e9)
    attention_weights = tf.nn.softmax(logits, axis=-1)
    return tf.matmul(attention_weights, value), attention_weights
```

---

### 2. 생성 모델 4종 비교 실험 (MNIST)

동일 데이터셋(MNIST)에서 4가지 생성 패러다임을 순차 구현하여 트레이드오프를 비교

| 모델 | 잠재 표현 | 생성 방식 | 학습 손실 |
|---|---|---|---|
| **Autoencoder** | 결정적 벡터 (dim=32) | 디코더 직접 복원 | MSE / BCE |
| **VAE** | 확률 분포 (μ, σ) | Reparameterization Trick | BCE + KL Divergence |
| **GAN** | 랜덤 노이즈 (dim=100) | Generator vs Discriminator 적대적 학습 | Binary Crossentropy |
| **Diffusion** | 노이즈 추가/제거 과정 | 반복적 Denoising | BCE |

- VAE `latent_dim=2` 설정으로 2D 잠재 공간 시각화 → 10개 클래스 군집 분포 확인
- Stable Diffusion v1.4 (`diffusers` 라이브러리) 텍스트-이미지 생성 파이프라인 실험 포함

---

## 📊 시각화 유틸리티 (`DLab/`)

```python
plot_latent_space()       # VAE 잠재 공간 2D 분포 시각화
gan_images()              # 학습 단계별 GAN 생성 이미지 확인
plot_denoising_results()  # Denoising Autoencoder 노이즈 제거 전후 비교
```

---

## 🛠 주요 트러블슈팅

### NaN Loss — Transformer 학습 불안정
- **원인**: 표준 Adam Optimizer 사용 시 초기 학습률이 과도하여 그래디언트 폭발
- **해결**: 논문 수식 기반 Warmup 스케줄러 직접 구현
  ```
  d_model^(-0.5) * min(step^(-0.5), step * warmup_steps^(-1.5))
  ```

### Mode Collapse — GAN 특정 클래스만 반복 생성
- **원인**: Discriminator가 Generator보다 빠르게 학습되어 유용한 그래디언트 신호 소멸
- **해결**: `half_batch` 분리 학습 + GAN 학습 시 `discriminator.trainable = False`로 Generator만 업데이트

### Posterior Collapse — VAE 잠재 공간 퇴화
- **원인**: 재구성 손실(BCE)과 KL Divergence 항의 스케일 불균형으로 KL 항이 0에 수렴
- **해결**: `latent_dim=2`로 압축 강제 + `plot_latent_space()`로 학습 중 잠재 공간 분포 모니터링

---

## ⚙️ 실행 환경

```
Python      3.10+
TensorFlow  2.x / Keras
HuggingFace diffusers
Jupyter Notebook
```

---

## 📌 향후 계획

- 소규모 Transformer 실험을 확장하여 Pre-training + Fine-tuning 기반 LLM 학습 파이프라인 구축
- MLOps 관점의 모델 성능 모니터링 및 자동 재학습 체계 구성