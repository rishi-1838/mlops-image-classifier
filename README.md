# MLOps Pipeline for Image Classification

End-to-end MLOps pipeline for training and serving a CIFAR-10 image classifier using ResNet-18, with MLflow experiment tracking and FastAPI model serving.

## Features
- ResNet-18 trained on CIFAR-10 with PyTorch
- MLflow for experiment tracking (loss, accuracy, hyperparameters)
- FastAPI REST endpoint for real-time inference
- Clean train/serve separation for production readiness

## Usage

### Train
```bash
pip install -r requirements.txt
python train.py --epochs 10 --lr 0.001 --batch_size 64
mlflow ui  # View experiments at localhost:5000
```

### Serve
```bash
uvicorn serve:app --reload
# POST /predict with an image file
```

## Tech Stack
- PyTorch · ResNet-18 · MLflow · FastAPI · CIFAR-10
