import os
import torch
import torch.nn as nn
import torch.nn.functional as F

VIDEO_DIR = os.path.join("features", "video")
TEXT_DIR  = os.path.join("features", "text")
JOINT_DIR = os.path.join("features", "joint")
MODEL_PATH = os.path.join("models", "joint_model.pt")

os.makedirs(JOINT_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# نفس الموديل اللي اتدرب
class JointProjector(nn.Module):
    def __init__(self, video_dim=512, text_dim=384, emb_dim=256):
        super().__init__()
        self.v = nn.Sequential(
            nn.Linear(video_dim, emb_dim),
            nn.ReLU(),
            nn.Linear(emb_dim, emb_dim)
        )
        self.t = nn.Sequential(
            nn.Linear(text_dim, emb_dim),
            nn.ReLU(),
            nn.Linear(emb_dim, emb_dim)
        )

    def forward(self, v_feat, t_feat):
        v_emb = self.v(v_feat)
        t_emb = self.t(t_feat)
        v_emb = F.normalize(v_emb, dim=-1)
        t_emb = F.normalize(t_emb, dim=-1)
        return v_emb, t_emb

# تحميل فيديو فيتشر
def load_video_feat(path):
    x = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(x, list):
        x = torch.tensor(x).float().mean(dim=0)  # temporal average
    elif isinstance(x, torch.Tensor) and x.dim() == 2:
        x = x.mean(dim=0)
    return x.float()

# تحميل نص فيتشر
def load_text_feat(path):
    x = torch.load(path, map_location="cpu", weights_only=False)
    if x.dim() == 2:
        x = x.squeeze(0)
    return x.float()

# تحميل الموديل المتدرب
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("joint_model.pt not found. Run train_joint_model.py first.")

model = JointProjector().to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

# نجيب الفيديوهات المشتركة
video_ids = {f.replace(".pt", "") for f in os.listdir(VIDEO_DIR)}
text_ids  = {f.replace(".pt", "") for f in os.listdir(TEXT_DIR)}
ids = sorted(list(video_ids.intersection(text_ids)))

print("Matched videos:", len(ids))

# إنشاء joint embedding
for vid in ids:
    v = load_video_feat(os.path.join(VIDEO_DIR, vid + ".pt")).to(DEVICE).unsqueeze(0)
    t = load_text_feat(os.path.join(TEXT_DIR, vid + ".pt")).to(DEVICE).unsqueeze(0)

    with torch.no_grad():
        v_emb, t_emb = model(v, t)
        joint = (v_emb + t_emb) / 2

    torch.save(joint.squeeze(0).cpu(), os.path.join(JOINT_DIR, vid + ".pt"))
    print("Saved joint embedding:", vid)

print("Joint embeddings created successfully.")