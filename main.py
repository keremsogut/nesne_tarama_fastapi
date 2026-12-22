import sys
import io
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse

CLASSES = ["Faces", "Motorbikes", "airplanes"]
device = torch.device("cpu")

class ObjectDetector(nn.Module):
	def __init__(self, base_model, num_classes):
		super(ObjectDetector, self).__init__()
		self.base_model = base_model
		self.num_classes = num_classes
		self.regressor = nn.Sequential(
			nn.Linear(base_model.fc.in_features, 128),
			nn.ReLU(),
			nn.Linear(128, 64),
			nn.ReLU(),
			nn.Linear(64, 32),
			nn.ReLU(),
			nn.Linear(32, 4),
			nn.Sigmoid()
		)
		self.classifier = nn.Sequential(
			nn.Linear(base_model.fc.in_features, 512),
			nn.ReLU(),
			nn.Dropout(),
			nn.Linear(512, 512),
			nn.ReLU(),
			nn.Dropout(),
			nn.Linear(512, self.num_classes)
		)
		self.base_model.fc = nn.Identity()

	def forward(self, x):
		features = self.base_model(x)
		bboxes = self.regressor(features)
		class_logits = self.classifier(features)
		return bboxes, class_logits

sys.modules["__main__"].ObjectDetector = ObjectDetector
model = torch.load("detector.pth", map_location=device, weights_only=False)
model.eval()

app = FastAPI()

@app.get("/")
def root():
	return {"status": "ok"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
	contents = await file.read()
	np_arr = np.frombuffer(contents, np.uint8)
	img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

	if img is None:
		return JSONResponse(status_code=400, content={"error": "gecersiz goruntu"})

	img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
	img = cv2.resize(img, (224, 224))
	img = img.astype("float32") / 255.0
	img = np.transpose(img, (2, 0, 1))
	img_tensor = torch.tensor(img, dtype=torch.float32).unsqueeze(0).to(device)

	with torch.no_grad():
		_, class_logits = model(img_tensor)
		probs = torch.softmax(class_logits, dim=1)
		max_prob, pred_idx = torch.max(probs, dim=1)

	label = CLASSES[pred_idx.item()]
	confidence = round(float(max_prob.item()), 4)

	return {"label": label, "probability": confidence}