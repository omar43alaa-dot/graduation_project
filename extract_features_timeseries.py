import os
import cv2
import torch
import torchvision.models as models
import torchvision.transforms as transforms

VIDEO_DIR = "videos"
FEATURE_DIR = "features/video"
os.makedirs(FEATURE_DIR, exist_ok=True)

# Pretrained CNN
model = models.resnet18(pretrained=True)
model = torch.nn.Sequential(*list(model.children())[:-1])
model.eval()

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

def extract_features(video_path):                                                          
    cap = cv2.VideoCapture(video_path)
    features = []

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    frame_id = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 1 frame per second (Time-Series)
        if frame_id % fps == 0:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            x = transform(frame).unsqueeze(0)
            with torch.no_grad():
                feat = model(x).squeeze().numpy()
            features.append(feat)

        frame_id += 1

    cap.release()
    return features

for video in os.listdir(VIDEO_DIR):
    if not video.endswith(".mp4"):
        continue

    vid = video.replace(".mp4", "")
    print(f"Extracting video features: {vid}")

    feats = extract_features(os.path.join(VIDEO_DIR, video))
    torch.save(feats, f"{FEATURE_DIR}/{vid}.pt")

print("✅ Video features extracted")
