import io
import torch
import torchvision
import torchvision.transforms as transforms
from PIL import Image
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse

app = FastAPI(title="CIFAR-10 Image Classifier")

CLASSES = ["airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"]

transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

model = torchvision.models.resnet18(pretrained=False, num_classes=10)
model.load_state_dict(torch.load("model.pth", map_location="cpu"))
model.eval()

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        output = model(tensor)
        probs = torch.softmax(output, dim=1)[0]
        pred_idx = probs.argmax().item()
    return JSONResponse({
        "prediction": CLASSES[pred_idx],
        "confidence": round(probs[pred_idx].item(), 4)
    })
