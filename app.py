import os
import re
import tempfile
import cv2
import torch

import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms
import streamlit as st
import time
from faster_whisper import WhisperModel
from transformers import AutoTokenizer, AutoModel, AutoModelForSeq2SeqLM, AutoModelForCausalLM
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu
import bert_score

# ========= CONFIG =========
MODEL_PATH = os.path.join("models", "joint_model.pt")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ========= Joint model (same as training) =========
class JointProjector(nn.Module):
    def __init__(self, video_dim=512, text_dim=384, emb_dim=256, dropout=0.2):
        super().__init__()
        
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
        
        self.attention = nn.Sequential(
            nn.Linear(emb_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )
        
        self.logit_scale = nn.Parameter(torch.ones([]) * 2.65) # Approx log(1/0.07)

    def forward(self, v_feat, t_feat):
        # Text
        t_emb = self.t_proj(t_feat)
        t_emb = F.normalize(t_emb, dim=-1)
        
        # Video (v_feat is T x 512)
        v = self.v_proj(v_feat) # T x 256
        attn_weights = F.softmax(self.attention(v), dim=0)
        v_emb = torch.sum(v * attn_weights, dim=0).unsqueeze(0) # 1 x 256
        v_emb = F.normalize(v_emb, dim=-1)
        
        return v_emb, t_emb

@st.cache_resource
def load_joint_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Missing {MODEL_PATH}. Run train_joint_model.py first.")
    m = JointProjector().to(DEVICE)
    state = torch.load(MODEL_PATH, map_location=DEVICE)
    m.load_state_dict(state)
    m.eval()
    return m

# ========= Video feature extractor (ResNet18) =========
@st.cache_resource
def load_resnet18_backbone():
    m = models.resnet18(pretrained=True)
    m = nn.Sequential(*list(m.children())[:-1])
    m.eval()
    return m

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

def extract_video_features_timeseries(video_path: str, max_seconds: int = 180):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Cannot open video.")

    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25
    max_frames = max_seconds * fps

    model_v = load_resnet18_backbone()
    feats = []
    frame_id = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_id > max_frames:
            break

        if frame_id % fps == 0:  # 1 frame/sec
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            x = transform(frame).unsqueeze(0)
            with torch.no_grad():
                f = model_v(x).squeeze().cpu()  # 512
            feats.append(f)

        frame_id += 1

    cap.release()
    if not feats:
        raise RuntimeError("No frames extracted.")

    feats = torch.stack(feats)   # T x 512
    return feats, feats.shape[0], fps

# ========= Text encoder (MiniLM) =========
@st.cache_resource
def load_minilm():
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
    mdl = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
    mdl.eval()
    return tok, mdl

def split_sentences(text: str):
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    sents = re.split(r"(?<=[.!?])\s+|\n+", text)
    sents = [s.strip() for s in sents if s and len(s.strip()) > 3]
    return sents

def embed_sentences(sentences):
    tok, mdl = load_minilm()
    inputs = tok(sentences, return_tensors="pt", padding=True, truncation=True)
    with torch.no_grad():
        emb = mdl(**inputs).last_hidden_state.mean(dim=1)  # B x 384
    return emb.cpu()

# ========= Local Whisper (optional) =========
@st.cache_resource
def load_whisper():
    # base is significantly more accurate than tiny while still being fast
    return WhisperModel("base", device="cpu", compute_type="int8")

def transcribe_local(video_path: str) -> str:
    whisper = load_whisper()
    segments, info = whisper.transcribe(video_path)
    text = " ".join(seg.text.strip() for seg in segments).strip()
    return text

# ========= Joint-based sentence ranking =========
def select_key_sentences(v_seq: torch.Tensor, text: str, top_k: int = 10):
    sents = split_sentences(text)
    if not sents:
        return [], ""

    # cap to avoid heavy compute
    sents = sents[:180]
    t384 = embed_sentences(sents)  # B x 384

    joint = load_joint_model()
    v = v_seq.to(DEVICE)     # T x 512
    t = t384.to(DEVICE)      # B x 384

    with torch.no_grad():
        v_emb, t_emb = joint(v, t) # v_emb: 1 x 256, t_emb: B x 256

    sims = (t_emb @ v_emb.t()).squeeze(1)  # B
    idx = torch.topk(sims, k=min(top_k, sims.shape[0])).indices.cpu().tolist()
    idx_set = set(idx)

    # keep original order (steps)
    selected = [s for i, s in enumerate(sents) if i in idx_set]
    selected_text = "\n".join(selected)
    return selected, selected_text

def make_extractive_summary(selected_sentences):
    # “ملخص” offline = overview + bullets من الجمل المختارة
    if not selected_sentences:
        return "No text available to summarize."

    overview = selected_sentences[0]
    bullets = selected_sentences[:10]
    out = []
    out.append(f"**Overview:** {overview}")
    out.append("")
    out.append("**Steps / Key Points:**")
    for s in bullets:
        out.append(f"- {s}")
    return "\n".join(out)

# ========= Model Loading & Summarization =========
@st.cache_resource
def load_abstractive_summarizer(model_choice):
    if model_choice == "Fast: FLAN-T5":
        model_name = "google/flan-t5-base"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(DEVICE)
        return tokenizer, model, "seq2seq"
    elif model_choice == "Balanced: BART":
        model_name = "sshleifer/distilbart-cnn-12-6"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(DEVICE)
        return tokenizer, model, "seq2seq"
    elif model_choice == "Detailed: Pegasus":
        model_name = "google/pegasus-xsum"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(DEVICE)
        return tokenizer, model, "seq2seq"
    elif model_choice == "AI Assistant Summary: Phi-3 Mini":
        model_name = "microsoft/Phi-3-mini-4k-instruct"
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        # Load in float16 to save memory if on GPU, else float32
        dtype = torch.float16 if DEVICE == "cuda" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True, torch_dtype=dtype).to(DEVICE)
        return tokenizer, model, "causal"

def generate_ai_summary(selected_text, model_choice):
    tokenizer, model, model_type = load_abstractive_summarizer(model_choice)
    
    start_time = time.time()
    
    if model_type == "seq2seq":
        inputs = tokenizer(selected_text, return_tensors="pt", truncation=True, max_length=1024).to(DEVICE)
        with torch.no_grad():
            summary_ids = model.generate(
                inputs["input_ids"], 
                max_length=150, 
                min_length=50, 
                length_penalty=1.5, 
                num_beams=4, 
                early_stopping=True
            )
        summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    else: # causal (Phi-3)
        prompt = f"<|user|>\nSummarize the following text accurately and concisely:\n{selected_text}\n<|end|>\n<|assistant|>\n"
        inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            outputs = model.generate(
                **inputs, 
                max_new_tokens=150, 
                do_sample=True,
                temperature=0.3,
            )
        output_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        if "<|assistant|>" in output_text:
            summary = output_text.split("<|assistant|>")[-1].strip()
        else:
            summary = output_text.replace(prompt, "").strip()

    inference_time = time.time() - start_time
    return summary, inference_time

# ========= Metrics Evaluation =========
def calculate_metrics(reference_text, generated_text):
    # ROUGE
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    rouge_scores = scorer.score(reference_text, generated_text)
    
    # BLEU
    ref_tokens = reference_text.split()
    gen_tokens = generated_text.split()
    try:
        bleu = sentence_bleu([ref_tokens], gen_tokens)
    except Exception:
        bleu = 0.0
    
    # BERTScore
    # We load a lightweight model for bertscore to avoid large downloads if possible, default is roberta-large
    P, R, F1 = bert_score.score([generated_text], [reference_text], lang="en", verbose=False)
    bert_f1 = F1.mean().item()
    
    # Semantic Similarity (Using MiniLM we already loaded)
    tok, mdl = load_minilm()
    inputs_ref = tok([reference_text], return_tensors="pt", padding=True, truncation=True)
    inputs_gen = tok([generated_text], return_tensors="pt", padding=True, truncation=True)
    with torch.no_grad():
        emb_ref = mdl(**inputs_ref).last_hidden_state.mean(dim=1)
        emb_gen = mdl(**inputs_gen).last_hidden_state.mean(dim=1)
    
    sim = torch.nn.functional.cosine_similarity(emb_ref, emb_gen).item()
    
    return {
        "ROUGE-1": rouge_scores['rouge1'].fmeasure,
        "ROUGE-2": rouge_scores['rouge2'].fmeasure,
        "ROUGE-L": rouge_scores['rougeL'].fmeasure,
        "BLEU": bleu,
        "BERTScore": bert_f1,
        "Semantic Similarity": sim
    }

# ========= UI =========
st.set_page_config(page_title="Video Summarizer", layout="centered")
st.title("🎬 Video Summarizer")
max_seconds = 300  # Process up to 5 minutes of video
top_k = 10         # Select top 10 key sentences

# NEW: Model selection dropdown
model_choice = st.selectbox(
    "Select AI Summarization Model",
    ["Fast: FLAN-T5", "Balanced: BART", "Detailed: Pegasus", "AI Assistant Summary: Phi-3 Mini"]
)

# No manual text input needed now - we will transcribe automatically
# use_local_whisper = st.checkbox("Auto-generate text from video audio (Local Whisper)", value=True)

uploaded_video = st.file_uploader("Upload video (.mp4)", type=["mp4"])

caps_text = ""
# If you still want the OPTION to upload text, we can keep it hidden, 
# but for now, we will focus on automatic extraction.

if uploaded_video is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(uploaded_video.read())
        video_path = tmp.name

    st.success("Video uploaded ✅")

    if st.button("Generate Offline Summary"):
        try:
            with st.spinner("1) Extracting video features..."):
                v_seq, timesteps, fps = extract_video_features_timeseries(video_path, max_seconds=max_seconds)

            text = caps_text
            if not text:
                with st.spinner("2) Transcribing video audio (Local Whisper)..."):
                    text = transcribe_local(video_path)

            if not text or len(text) < 20:
                st.error("Could not extract enough text from the video. Please try a different video.")
            else:
                with st.spinner("3) Selecting key sentences (joint model)..."):
                    selected_list, selected_text = select_key_sentences(v_seq, text, top_k=top_k)

                summary = make_extractive_summary(selected_list)

                with st.spinner(f"4) AI is rewriting your summary using {model_choice}..."):
                    ai_refined_summary, inf_time = generate_ai_summary(selected_text, model_choice)

                with st.spinner("5) Calculating evaluation metrics..."):
                    metrics = calculate_metrics(selected_text, ai_refined_summary)

                st.subheader("✨ Final AI Summary (Accurate & Smooth)")
                st.info(ai_refined_summary)
                
                st.subheader("📊 Evaluation Metrics")
                cols = st.columns(3)
                cols[0].metric("Inference Time", f"{inf_time:.2f} s")
                cols[1].metric("ROUGE-1", f"{metrics['ROUGE-1']:.2f}")
                cols[2].metric("ROUGE-L", f"{metrics['ROUGE-L']:.2f}")
                
                cols2 = st.columns(3)
                cols2[0].metric("BLEU Score", f"{metrics['BLEU']:.2f}")
                cols2[1].metric("BERTScore F1", f"{metrics['BERTScore']:.2f}")
                cols2[2].metric("Semantic Similarity", f"{metrics['Semantic Similarity']:.2f}")

                st.subheader("✅ Selected Key Points (Extractive Reference)")
                st.markdown(summary)

                with st.expander("📝 View original sentences"):
                    st.text(selected_text)

        except Exception as e:
            st.error(f"Error: {e}")

    try:
        os.remove(video_path)
    except Exception:
        pass