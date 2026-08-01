from flask import Flask, render_template, request, redirect, url_for, session, jsonify
from functools import wraps
import requests
import base64
from PIL import Image
import io
import pickle
import pandas as pd
import whisper
import speech_recognition as sr
from gtts import gTTS
import uuid
import os
import re
import subprocess
from langdetect import detect
from werkzeug.security import generate_password_hash, check_password_hash
import sqlite3

app = Flask(__name__)
app.secret_key = "secret123"
UPLOADS_DIR = "uploads"

# ---------------- DATABASE SETUP ----------------
DATABASE = 'users.db'

def get_db_connection():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Create users table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Insert default users if they don't exist
    default_users = [
        ('admin', generate_password_hash('admin123')),
        ('farmer', generate_password_hash('farmer123'))
    ]
    
    for username, password_hash in default_users:
        cursor.execute('SELECT id FROM users WHERE username = ?', (username,))
        if cursor.fetchone() is None:
            cursor.execute('INSERT INTO users (username, password_hash) VALUES (?, ?)',
                          (username, password_hash))
    
    conn.commit()
    conn.close()

# Initialize database on startup
init_db()

# ---------------- AUTHENTICATION DECORATOR ----------------
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# ---------------- OLLAMA ----------------
OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "Jayasimma/Puzhavan:latest"

# ---------------- LOAD ML MODEL ----------------
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
le = pickle.load(open("label_encoder.pkl", "rb"))

# ---------------- LOAD WHISPER ----------------
whisper_model = whisper.load_model("base")

# ---------------- GROUPED FEATURES ----------------
GROUPS = {
    "group1": [
        'High_Resolution_RGB','Multispectral_Images','Thermal_Images',
        'Temporal_Images','Spatial_Resolution','GPS_Coordinates',
        'Field_Boundaries','Elevation_Data'
    ],
    "group2": [
        'Canopy_Coverage','NDVI','SAVI','Chlorophyll_Content',
        'Leaf_Area_Index','Crop_Stress_Indicator','Temperature',
        'Humidity','Rainfall','Wind_Speed','Soil_Moisture',
        'Soil_pH','Organic_Matter'
    ],
    "group3": [
        'Pest_Hotspots','Weed_Coverage','Pest_Damage',
        'Crop_Growth_Stage','Expected_Yield','Crop_Type',
        'Water_Flow','Drainage_Features','Snow_Flag','Snow_Severity'
    ]
}

ALL_FEATURES = sum(GROUPS.values(), [])

# ---------------- IMAGE ENCODER ----------------
def encode_image(image_file):
    image = Image.open(image_file)
    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")

# ---------------- SPEECH TO TEXT ----------------
def detect_audio_language(audio_path):
    audio = whisper.load_audio(audio_path)
    audio = whisper.pad_or_trim(audio)
    mel = whisper.log_mel_spectrogram(audio).to(whisper_model.device)
    _, probabilities = whisper_model.detect_language(mel)

    best_lang = max(probabilities, key=probabilities.get)
    return normalize_language(best_lang)

# ---------------- LANGUAGE DETECTION ----------------
def detect_language(text):
    text = (text or "").strip()

    if not text:
        return "en"

    # Prefer script detection for short or mixed inputs where langdetect is unreliable.
    if re.search(r"[\u0C00-\u0C7F]", text):
        return "te"
    if re.search(r"[\u0900-\u097F]", text):
        return "hi"

    try:
        lang = detect(text)
        if lang in ["hi", "te"]:
            return lang
        return "en"
    except:
        return "en"


def transcript_has_native_script(text):
    text = (text or "").strip()
    return bool(
        re.search(r"[\u0C00-\u0C7F]", text) or
        re.search(r"[\u0900-\u097F]", text)
    )


def normalize_language(lang_code):
    lang_code = (lang_code or "").strip().lower()

    aliases = {
        "english": "en",
        "hindi": "hi",
        "telugu": "te"
    }

    if lang_code in aliases:
        return aliases[lang_code]
    if lang_code in ["en", "hi", "te"]:
        return lang_code
    return "en"


def language_name(lang_code):
    return {
        "en": "English",
        "hi": "Hindi",
        "te": "Telugu"
    }.get(lang_code, "English")


def speech_locale(lang_code):
    return {
        "en": "en-IN",
        "hi": "hi-IN",
        "te": "te-IN"
    }.get(lang_code, "en-IN")


def google_speech_to_text(audio_path, lang_code):
    recognizer = sr.Recognizer()

    with sr.AudioFile(audio_path) as source:
        audio_data = recognizer.record(source)

    transcript = recognizer.recognize_google(
        audio_data,
        language=speech_locale(lang_code)
    )
    return transcript.strip()


def convert_audio_to_wav(source_path):
    ensure_uploads_dir()
    wav_path = os.path.join(UPLOADS_DIR, f"processed_audio_{uuid.uuid4().hex}.wav")
    command = [
        "ffmpeg",
        "-y",
        "-i",
        source_path,
        "-ac", "1",
        "-ar", "16000",
        wav_path
    ]

    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "ffmpeg conversion failed")

    return wav_path


def ensure_uploads_dir():
    if not os.path.exists(UPLOADS_DIR):
        os.makedirs(UPLOADS_DIR)


def clean_response_text(text):
    text = (text or "").replace("*", "").replace("#", "")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

# ---------------- TEXT TO SPEECH ----------------
def text_to_speech(text, lang="en"):
    if not os.path.exists("static"):
        os.makedirs("static")

    filename = f"static/audio_{uuid.uuid4().hex}.mp3"
    tts = gTTS(text=text, lang=lang)
    tts.save(filename)
    return filename

# ---------------- LOGIN ----------------
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        
        conn = get_db_connection()
        user = conn.execute('SELECT * FROM users WHERE username = ?', (username,)).fetchone()
        conn.close()
        
        if user and check_password_hash(user['password_hash'], password):
            session['user_id'] = username
            session.permanent = True
            return redirect(url_for('group_form'))
        else:
            return render_template("login_premium.html", error="Invalid username or password")
    
    return render_template("login_premium.html")

# ---------------- LOGOUT ----------------
@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for('login'))

# ---------------- REGISTRATION ----------------
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        confirm_password = request.form.get("confirm_password")
        
        # Validation
        if not username or not password:
            return render_template("register_premium.html", error="All fields are required")
        
        if len(username) < 3:
            return render_template("register_premium.html", error="Username must be at least 3 characters")
        
        if len(password) < 6:
            return render_template("register_premium.html", error="Password must be at least 6 characters")
        
        if password != confirm_password:
            return render_template("register_premium.html", error="Passwords do not match")
        
        # Check if user exists
        conn = get_db_connection()
        existing_user = conn.execute('SELECT id FROM users WHERE username = ?', (username,)).fetchone()
        
        if existing_user:
            conn.close()
            return render_template("register_premium.html", error="Username already exists")
        
        # Register new user
        password_hash = generate_password_hash(password)
        conn.execute('INSERT INTO users (username, password_hash) VALUES (?, ?)',
                   (username, password_hash))
        conn.commit()
        conn.close()
        
        return render_template("register_premium.html", success="Registration successful! Please login.")
    
    return render_template("register_premium.html")

# ---------------- GROUP FORM ----------------
@app.route("/", methods=["GET", "POST"])
@login_required
def group_form():
    step = int(request.args.get("step", 1))

    if "data" not in session:
        session["data"] = {}

    group_keys = list(GROUPS.keys())

    if request.method == "POST":
        for field in GROUPS[group_keys[step-1]]:
            session["data"][field] = request.form.get(field)

        session.modified = True
        step += 1

        if step > len(GROUPS):
            return redirect(url_for("predict"))

        return redirect(url_for("group_form", step=step))

    current_group = GROUPS[group_keys[step-1]]

    return render_template("group_form.html",
                           fields=current_group,
                           step=step,
                           total=len(GROUPS))

# ---------------- PREDICT ----------------
@app.route("/predict")
@login_required
def predict():
    data = session.get("data", {})

    # Convert None values to 0 for numeric fields and handle Crop_Type
    input_values = []
    for col in ALL_FEATURES:
        value = data.get(col)
        if value is None or value == "":
            input_values.append(0)
        else:
            try:
                input_values.append(float(value))
            except ValueError:
                input_values.append(0)

    input_df = pd.DataFrame([input_values], columns=ALL_FEATURES)

    if "Crop_Type" in input_df.columns:
        crop_type = data.get("Crop_Type")
        if crop_type and crop_type in le.classes_:
            input_df["Crop_Type"] = le.transform([crop_type])[0]
        else:
            # Default to first known crop type if invalid
            input_df["Crop_Type"] = le.transform([le.classes_[0]])[0]

    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)[0]

    result = "🌱 Healthy Crop" if prediction == 1 else "⚠️ Unhealthy Crop"

    return render_template("predict.html", result=result, data=data)

# ---------------- CHAT PAGE ----------------
@app.route("/chat")
@login_required
def chat():
    return render_template("chat.html")

# ---------------- CHAT API ----------------
@app.route("/ask", methods=["POST"])
def ask():
    try:
        user_text = request.form.get("text", "")
        image_file = request.files.get("image")
        audio_file = request.files.get("audio")
        selected_lang = normalize_language(request.form.get("language", ""))
        transcript = user_text.strip()
        input_mode = "text"
        detected_lang = selected_lang or "en"

        # -------- AUDIO INPUT --------
        if audio_file:
            ensure_uploads_dir()
            original_name = (audio_file.filename or "").lower()
            audio_ext = ".webm"
            if original_name.endswith(".wav"):
                audio_ext = ".wav"
            elif original_name.endswith(".mp3"):
                audio_ext = ".mp3"
            elif original_name.endswith(".ogg"):
                audio_ext = ".ogg"
            elif original_name.endswith(".m4a"):
                audio_ext = ".m4a"

            raw_audio_path = os.path.join(UPLOADS_DIR, f"uploaded_audio_{uuid.uuid4().hex}{audio_ext}")
            processed_audio_path = None
            audio_detected_lang = "en"
            audio_file.save(raw_audio_path)
            input_mode = "audio"

            try:
                processed_audio_path = convert_audio_to_wav(raw_audio_path)
                audio_detected_lang = selected_lang or detect_audio_language(processed_audio_path)
                transcript = google_speech_to_text(processed_audio_path, audio_detected_lang)
                user_text = transcript

                # A manual dropdown choice overrides auto-detection for voice input.
                if selected_lang:
                    detected_lang = selected_lang
                else:
                    # Keep Whisper's audio-language guess unless the transcript contains native script.
                    transcript_detected_lang = detect_language(transcript)
                    if transcript_has_native_script(transcript):
                        detected_lang = transcript_detected_lang
                    else:
                        detected_lang = audio_detected_lang
            except sr.UnknownValueError:
                return jsonify({"error": "Could not understand the recorded speech. Please speak clearly and try again."}), 400
            except sr.RequestError as exc:
                return jsonify({"error": f"Google Speech Recognition is unavailable: {exc}"}), 500
            except Exception as exc:
                return jsonify({"error": f"Audio processing failed: {exc}"}), 500

        if input_mode == "text":
            detected_lang = selected_lang or detect_language(transcript)

        if not transcript and not image_file:
            return jsonify({"error": "Please enter a message, record audio, or upload an image."}), 400

        if not transcript and image_file:
            transcript = "Analyze this crop image and explain what you observe."
            user_text = transcript

        # -------- IMAGE --------
        images = []
        if image_file:
            try:
                encoded_img = encode_image(image_file)
                images.append(encoded_img)
            except Exception as exc:
                return jsonify({"error": f"Image processing failed: {exc}"}), 400

        # -------- LLM CALL --------
        payload = {
            "model": MODEL_NAME,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        f"Detected language: {language_name(detected_lang)}. "
                        f"Reply strictly in {language_name(detected_lang)} only. "
                        "Do not switch to English unless the user's message is in English. "
                        f"User message: {user_text}"
                    ),
                    "images": images if images else None
                }
            ],
            "stream": False
        }

        response = requests.post(OLLAMA_URL, json=payload, timeout=120)
        response.raise_for_status()
        result = response.json()

        answer_text = clean_response_text(result.get("message", {}).get("content", ""))
        if not answer_text:
            return jsonify({"error": "The model returned an empty response."}), 502

        # -------- TTS --------
        try:
            audio_path = text_to_speech(answer_text, detected_lang)
        except Exception as exc:
            return jsonify({"error": f"Text-to-speech failed: {exc}"}), 500

        return jsonify({
            "transcript": transcript,
            "answer": answer_text,
            "audio": audio_path,
            "language": detected_lang,
            "input_mode": input_mode
        })
    except requests.RequestException as exc:
        return jsonify({"error": f"Model server request failed: {exc}"}), 502
    except ValueError as exc:
        return jsonify({"error": f"Invalid response from model server: {exc}"}), 502
    except Exception as exc:
        return jsonify({"error": f"Unexpected server error: {exc}"}), 500

# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True)