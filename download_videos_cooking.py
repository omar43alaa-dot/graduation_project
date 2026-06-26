import subprocess
import os
import sys
import ijson

# ================= PATHS =================
yt_dlp_path = r"C:\Users\omara\yt-dlp\yt-dlp.exe"
ffmpeg_path = r"C:\ffmpeg-8.0.1-essentials_build\bin\ffmpeg.exe"
caption_path = r"C:\Users\omara\OneDrive\Desktop\PROJECT GRAD\howto100m_metadata.json"

# ================= CHECK TOOLS =================
if not os.path.isfile(yt_dlp_path):
    print("Error: yt-dlp not found!")
    sys.exit(1)

if not os.path.isfile(ffmpeg_path):
    print("Error: ffmpeg not found at:", ffmpeg_path)
    sys.exit(1)

# ================= FOLDERS =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
video_folder = os.path.join(BASE_DIR, "videos")
captions_folder = os.path.join(BASE_DIR, "captions")

os.makedirs(video_folder, exist_ok=True)
os.makedirs(captions_folder, exist_ok=True)

# ================= VIDEO IDS =================
video_ids = [
    'nVbIUDjzWY4', 'CTPAZ2euJ2Q', 'rwmt7Cbuvfs',
    'HnTLh99gcxY', 'EyP3HVhg1u0', 'w6zbbdK1ewY',
    'RAidUDTPZ-k', 'nssig0FNZVU', 'm2YyhYyleII',
    'u5B1RAufWVM', 'M1Ta54rkeQQ'
]

# ================= CAPTIONS =================
def get_captions(video_id, caption_path):
    captions = []

    if not os.path.isfile(caption_path):
        print("Caption file not found:", caption_path)
        return captions

    with open(caption_path, "rb") as f:
        parser = ijson.kvitems(f, "")
        for vid, data in parser:
            if vid == video_id:
                captions = [t for t in data.get("text", []) if t]
                break

    return captions

# ================= MAIN LOOP =================
for video_id in video_ids:
    print(f"\n=== Processing {video_id} ===")
    video_path = os.path.join(video_folder, f"{video_id}.mp4")
    caption_file_path = os.path.join(captions_folder, f"{video_id}.txt")

    # ---------- DOWNLOAD VIDEO ----------
    if not os.path.exists(video_path):
        print("Downloading video...")
        cmd = [
            yt_dlp_path,
            "--ffmpeg-location", ffmpeg_path,
            "-f", "bestvideo+bestaudio/best",
            "--merge-output-format", "mp4",
            "-o", video_path,
            f"https://www.youtube.com/watch?v={video_id}"
        ]
        subprocess.run(cmd)
        print("Download finished.")
    else:
        print("Video already exists.")

    # ---------- GET CAPTIONS ----------
    if not os.path.exists(caption_file_path):
        captions = get_captions(video_id, caption_path)
        if captions:
            with open(caption_file_path, "w", encoding="utf-8") as f:
                f.write("\n".join(captions))
            print(f"Saved captions: {len(captions)} lines")
        else:
            print(f"No captions found for {video_id}.")
    else:
        print("Captions already exist.")

print("\nALL VIDEOS PROCESSED SUCCESSFULLY")
