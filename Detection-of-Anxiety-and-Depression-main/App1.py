from flask import Flask, render_template, request, Response
import cv2
import numpy as np
import librosa
import os

app = Flask(__name__)


# ---------------- HOME ---------------- #
@app.route('/')
def index():
    return render_template("index.html")

@app.route('/home')
def home():
    return render_template("index.html")


# ---------------- PHQ9 ---------------- #
@app.route('/qstn')
def phq():
    return render_template("phq9.html", data="Anxiety and Depression Detection")



# ========================================================
#      REAL FACE DETECTION (NO ML MODEL – ONLY DETECT)
# ========================================================

camera = cv2.VideoCapture(0)

def gen_frames():
    face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

    while True:
        success, frame = camera.read()
        if not success:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        # Draw face boxes
        for (x, y, w, h) in faces:
            cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)
            cv2.putText(frame, "Face Detected", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/face')
def face():
    return render_template("face.html", data="Live Face Detection Enabled")

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')



# ========================================================
#        REAL VOICE RECORDING (BROWSER MIC)
# ========================================================

@app.route('/voice')
def voice():
    return render_template("voice_live.html")



# ========================================================
#           REAL VOICE ANALYZER (LIBROSA)
# ========================================================
@app.route('/voice_analyzer', methods=['POST'])
def voice_analyzer():
    if "audio" not in request.files:
        return "No audio received"

    audio_file = request.files["audio"]
    path = "temp_voice.wav"
    audio_file.save(path)

    # Load audio
    y, sr = librosa.load(path, sr=22050)

    # Extract meaningful features
    mfcc = np.mean(librosa.feature.mfcc(y=y, sr=sr).T, axis=0)
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))
    rms = np.mean(librosa.feature.rms(y=y))

    # Simple rule-based detection
    if rms < 0.02:
        result = "Voice shows **low energy** → Possible Depression"
    elif zcr > 0.1:
        result = "Voice shows **high pitch variation** → Possible Anxiety"
    else:
        result = "Normal / Calm Speech Pattern"

    os.remove(path)
    return result



# ---------------- RUN FLASK ---------------- #
if __name__ == "__main__":
    app.run(debug=True)
