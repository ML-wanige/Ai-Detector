from flask import Flask, request, jsonify, render_template
import cv2
import requests
import os
import tempfile
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)

API_USER   = os.getenv("SIGHTENGINE_USER")
API_SECRET = os.getenv("SIGHTENGINE_SECRET")
print("=== API USER LOADED:", API_USER if API_USER else "MISSING ❌")

def extract_frames(video_path, num_frames=5):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    interval = max(total_frames // num_frames, 1)
    frames = []
    for i in range(num_frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i * interval)
        ret, frame = cap.read()
        if ret:
            frames.append(frame)
    cap.release()
    return frames

def check_frame(frame):
    _, buffer = cv2.imencode('.jpg', frame)
    jpg_bytes = buffer.tobytes()

    print(">>> Sending frame to Sightengine...")
    response = requests.post(
        "https://api.sightengine.com/1.0/check.json",
        files={"media": ("frame.jpg", jpg_bytes, "image/jpeg")},
        data={
            "models": "genai",
            "api_user": API_USER,
            "api_secret": API_SECRET
        }
    )

    print(">>> Status:", response.status_code)
    print(">>> Response:", response.text[:400])

    if response.status_code != 200:
        return 0.0

    try:
        data = response.json()
        # Sightengine returns ai probability directly
        score = data.get("type", {}).get("ai_generated", 0.0)
        print(">>> AI score:", score)
        return score
    except Exception as e:
        print(">>> Parse error:", e)
        return 0.0

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/analyze", methods=["POST"])
def analyze():
    try:
        if "video" not in request.files:
            return jsonify({"error": "No video uploaded"}), 400

        video = request.files["video"]
        print(">>> Video received:", video.filename)

        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            video.save(tmp.name)
            tmp_path = tmp.name

        print(">>> Extracting frames...")
        frames = extract_frames(tmp_path)
        print(">>> Frames extracted:", len(frames))

        scores = [check_frame(f) for f in frames]
        avg_score = sum(scores) / len(scores) if scores else 0
        os.unlink(tmp_path)

        print(">>> Final avg score:", avg_score)
        return jsonify({
            "score": round(avg_score * 100, 2),
            "verdict": "AI Generated" if avg_score > 0.5 else "Likely Real",
            "frames_analyzed": len(scores)
        })

    except Exception as e:
        print(">>> SERVER ERROR:", e)
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)