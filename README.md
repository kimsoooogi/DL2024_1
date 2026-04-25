# 🚀 Deep Learning Project 2024 (DL2024_1)

딥러닝 모델의 성능 비교 및 생성 모델(GAN, VAE) 실험을 진행한 스터디입니다.

## 🛠 주요 구현 내용
- **Voice Recognition & ML**: Whisper 기반 음성 처리 및 Decision Tree, SVM, CNN 모델 성능 비교
- **Generative Models**: 
    - [cite_start]**VAE (Variational AutoEncoder)**: 잠재 공간(Latent Space) 시각화 및 데이터 생성 
    - [cite_start]**GAN (Generative Adversarial Network)**: 적대적 생성 신경망을 이용한 이미지 생성 실험 
- [cite_start]**Denoising**: 노이즈 제거 오토인코더를 활용한 이미지 복원 실습 

## 📊 시각화 도구 (`src/plot_output.py`)
- `plot_latent_space`: VAE의 잠재 공간 분포 시각화
- `gan_images`: 학습 단계별 생성된 이미지 확인
- `plot_denoising_results`: 노이즈 제거 전후 결과 비교