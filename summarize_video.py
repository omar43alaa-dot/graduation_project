import os
from openai import OpenAI

client = OpenAI(api_key="YOUR_API_KEY_HERE")
features_folder = "features"

for vid in os.listdir(features_folder):
    captions = []
    for file in os.listdir(os.path.join(features_folder, vid)):
        if file.endswith("_t.pt"):
            cap_file = file.replace("_t.pt",".txt")
            with open(os.path.join("clips",vid,cap_file),"r",encoding="utf-8") as f:
                captions.append(f.read())
    text_data = " ".join(captions[:100])
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role":"system","content":"You are a video summarizer."},
            {"role":"user","content":f"Summarize this cooking video: {text_data}"}
        ]
    )
    print(f"=== Summary for {vid} ===")
    print(response.choices[0].message.content)
