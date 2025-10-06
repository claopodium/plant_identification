import torch
import torch.nn as nn
from torchvision import transforms, models
from torchvision.models import ResNet50_Weights
import pandas as pd
from PIL import Image
from flask import Flask, request, render_template

app = Flask(__name__)

model = models.resnet50(weights=ResNet50_Weights.DEFAULT)
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, 59) 
model.eval()

# 加载权重（映射到 CPU）
model.load_state_dict(torch.load("C:\\Users\\34498\\fern_resnet50.pth", map_location=torch.device('cpu')))

df = pd.read_csv("C:\\Users\\34498\\ferns_web\\specieslist.csv")
familylist = df["family"].tolist()
genuslist = df["genus"].tolist()
Latin_name = df["Latin_name"].tolist()
latin_to_taxon = {Latin_name[i]: (genuslist[i], familylist[i]) for i in range(len(familylist))}

# 预处理
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        if "file" not in request.files:
            return "没有上传文件"
        file = request.files["file"]
        if file.filename == "":
            return "没有选择文件"

        # 读取图片
        img = Image.open(file.stream).convert("RGB")
        img_tensor = transform(img).unsqueeze(0)


        with torch.no_grad():
            outputs = model(img_tensor)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            possibility, predicted = torch.max(probs, 1)

        pred_idx = predicted.item()
        Latin_name.sort()
        latin, (genus, family) = Latin_name[pred_idx], latin_to_taxon[Latin_name[pred_idx]]
        
        return render_template("index.html", result=f"{family} {genus} {latin}: {possibility.item()*100:.4f}%")
    return render_template("index.html")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)






