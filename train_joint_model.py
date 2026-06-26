# train_joint_model.py
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VIDEO_DIR = os.path.join("features", "video")
TEXT_DIR  = os.path.join("features", "text")
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ================= Model =================
class JointProjector(nn.Module):
    def __init__(self, video_dim=512, text_dim=384, emb_dim=256, dropout=0.2):
        super().__init__()
        
        # Video Projection (MLP with Norm and Dropout)
        self.v_proj = nn.Sequential(
            nn.Linear(video_dim, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
            nn.Linear(emb_dim, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(emb_dim, emb_dim),
        )
        
        # Text Projection
        self.t_proj = nn.Sequential(
            nn.Linear(text_dim, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
            nn.Linear(emb_dim, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(emb_dim, emb_dim),
        )
        
        # Attention-based Temporal Pooling for Video
        self.attention = nn.Sequential(
            nn.Linear(emb_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )
        
        # Learnable Temperature (Logit Scale)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def forward(self, v_feat, t_feat):
        """
        v_feat: List of (T_i x 512) or (B x T x 512)
        t_feat: (B x 384)
        """
        # 1. Project Text
        t_emb = self.t_proj(t_feat)
        t_emb = F.normalize(t_emb, dim=-1)
        
        # 2. Project and Pool Video
        v_embs = []
        for v in v_feat:
            # v: T x 512
            v = self.v_proj(v) # T x 256
            
            # Attention Pooling
            attn_weights = F.softmax(self.attention(v), dim=0) # T x 1
            v_pooled = torch.sum(v * attn_weights, dim=0)    # 256
            v_embs.append(v_pooled)
            
        v_emb = torch.stack(v_embs)
        v_emb = F.normalize(v_emb, dim=-1)
        
        return v_emb, t_emb, self.logit_scale.exp()

# ================= Load helpers =================
def load_video_feat(path: str) -> torch.Tensor:
    """
    Returns (T x 512) sequence
    """
    x = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(x, list):
        x = torch.tensor(np.array(x)).float()
    elif isinstance(x, torch.Tensor):
        x = x.float()
    else:
        x = torch.tensor(x).float()
        
    if x.dim() == 1:
        x = x.unsqueeze(0)
    return x

def load_text_feat(path: str) -> torch.Tensor:
    x = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(x, torch.Tensor) and x.dim() == 2:
        x = x.squeeze(0)
    return x.float()

# ================= Evaluation =================
@torch.no_grad()
def eval_binary_metrics(model, ids, device="cpu", threshold=None):
    model.eval()
    V_raw, T = [], []
    for vid in ids:
        V_raw.append(load_video_feat(os.path.join(VIDEO_DIR, vid + ".pt")).to(device))
        T.append(load_text_feat(os.path.join(TEXT_DIR, vid + ".pt")))
    T = torch.stack(T).to(device)

    v_emb, t_emb, scale = model(V_raw, T)
    sims = (v_emb @ t_emb.t()) * scale
    sims = sims.detach().cpu().numpy()

    N = sims.shape[0]
    y_true = np.zeros((N, N), dtype=np.int32)
    np.fill_diagonal(y_true, 1)

    scores = sims.reshape(-1)
    labels = y_true.reshape(-1)

    if threshold is None:
        ts = np.linspace(scores.min(), scores.max(), 200)
        best_f1, best_t = -1.0, ts[0]
        for t in ts:
            preds = (scores >= t).astype(np.int32)
            tp = int(((preds == 1) & (labels == 1)).sum())
            fp = int(((preds == 1) & (labels == 0)).sum())
            fn = int(((preds == 0) & (labels == 1)).sum())
            precision = tp / (tp + fp + 1e-9)
            recall    = tp / (tp + fn + 1e-9)
            f1        = 2 * precision * recall / (precision + recall + 1e-9)
            if f1 > best_f1:
                best_f1, best_t = f1, t
        threshold = float(best_t)

    preds = (scores >= threshold).astype(np.int32)
    tp = int(((preds == 1) & (labels == 1)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())

    accuracy  = (tp + tn) / (tp + tn + fp + fn + 1e-9)
    precision = tp / (tp + fp + 1e-9)
    recall    = tp / (tp + fn + 1e-9)
    f1        = 2 * precision * recall / (precision + recall + 1e-9)

    return {
        "threshold": threshold,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }

# ================= Collect matched ids =================
video_ids = {f.replace(".pt", "") for f in os.listdir(VIDEO_DIR) if f.endswith(".pt")}
text_ids  = {f.replace(".pt", "") for f in os.listdir(TEXT_DIR)  if f.endswith(".pt")}
ids = sorted(list(video_ids.intersection(text_ids)))

if len(ids) < 2:
    raise RuntimeError("Need at least 2 matched video/text pairs to train.")

print(f"Matched pairs: {len(ids)}")

# ================= Train =================
model = JointProjector().to(DEVICE)
# AdamW is better for regularization
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

EPOCHS = 50
BATCH = 8
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0.0
    steps = 0

    for i in range(0, len(ids), BATCH):
        batch_ids = ids[i:i + BATCH]
        v_batch, t_batch = [], []
        
        for vid in batch_ids:
            v_feat = load_video_feat(os.path.join(VIDEO_DIR, vid + ".pt")).to(DEVICE)
            t_feat = load_text_feat(os.path.join(TEXT_DIR, vid + ".pt")).to(DEVICE)
            
            # Data Augmentation: Feature Noise
            if model.training:
                v_feat = v_feat + torch.randn_like(v_feat) * 0.01
                t_feat = t_feat + torch.randn_like(t_feat) * 0.01
                
            v_batch.append(v_feat)
            t_batch.append(t_feat)

        t_batch = torch.stack(t_batch) # B x 384
        
        v_emb, t_emb, scale = model(v_batch, t_batch)
        
        logits = (v_emb @ t_emb.t()) * scale
        labels = torch.arange(len(batch_ids), device=DEVICE)

        loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)) / 2

        opt.zero_grad()
        loss.backward()
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        total_loss += float(loss.item())
        steps += 1

    scheduler.step()
    avg_loss = total_loss / max(1, steps)
    if epoch % 10 == 0 or epoch == 1:
        print(f"Epoch {epoch}/{EPOCHS} | loss = {avg_loss:.4f} | scale = {float(scale):.2f} | lr = {opt.param_groups[0]['lr']:.6f}")

# ================= Save =================
save_path = os.path.join(MODEL_DIR, "joint_model.pt")
torch.save(model.state_dict(), save_path)
print("Saved:", save_path)

# ================= Final Metrics =================
metrics = eval_binary_metrics(model, ids, device=DEVICE)
print("\n===== FINAL MODEL PERFORMANCE =====")
print(f"Final Accuracy : {metrics['accuracy']:.4f}")
print(f"Final F1 Score  : {metrics['f1']:.4f}")
print(f"(thr={metrics['threshold']:.4f}, tp={metrics['tp']}, fp={metrics['fp']}, fn={metrics['fn']})")
print("===================================")