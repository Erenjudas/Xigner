# Xigner

Pakistan Sign Language (PSL) alphabet recognition and real-time neural network visualization prototype.

Xigner combines 21-point hand landmark detection (MediaPipe Tasks) with a custom PyTorch MLP (`PSLMLP`) and an interactive Streamlit + HTML5 Canvas interface that displays live forward-pass activations instead of just printing a label.

## Model Summary (`PSLMLP`)
- **Framework:** PyTorch
- **Checkpoint:** `PSL_Neural_Network/psl_37class_mlp.pth`
- **Architecture:** `42 -> 128 -> 64 -> 32 -> 37` (BatchNorm, ReLU, Dropout)
- **Trainable Parameters:** 17,445
- **Optimizer / Loss:** AdamW (`lr=0.001`) / Cross-Entropy
- **Input:** 42 standardized features (X, Y coordinates of 21 right-hand landmarks)
- **Output:** 37 Urdu alphabet classes
- **Dataset:** [Pakistan Sign Language Dataset (OpenPose)](https://www.kaggle.com/datasets/saadbutt321/pakistan-sign-language-dataset) — 5,112 right-hand samples

## Initial Offline Evaluation
Evaluated on a 767-sample held-out random test split (3,578 train / 767 val / 767 test):
- **Test Accuracy:** 99.87% (766 / 767 correct)
- **Macro F1:** 99.90%
- **Top-3 Accuracy:** 100.00%
- **ECE:** 0.001763
- **Brier Score:** 0.003319

The single misclassification predicted `ڈ` as `م` (96.61% confidence). These metrics reflect an offline random split on OpenPose coordinates, not proven real-world webcam accuracy.

## Research Note
The checkpoint was trained on OpenPose-derived coordinates, while live inference uses MediaPipe Tasks (`HandLandmarker`). Matching landmark count does not guarantee matching coordinate distributions, so live predictions are gated behind an experimental toggle and tracked in the **Check Accuracy** tab (exportable to CSV).

## Tech Stack
- PyTorch
- Streamlit
- OpenCV (`opencv-python-headless`)
- MediaPipe Tasks (`HandLandmarker`)
- NumPy, Pandas, HTML5 Canvas

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
