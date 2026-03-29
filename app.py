from flask import Flask, request, jsonify
from flask_cors import CORS
import noisereduce as nr
import librosa
import soundfile as sf
import whisper
import os
import subprocess
from jiwer import wer
from deep_translator import GoogleTranslator

app = Flask(__name__)
CORS(app)

print("Loading Whisper model...")
model = whisper.load_model("base")
print("Model loaded!")

@app.route("/")
def home():
    return "Speech Recognition API is running"

@app.route("/transcribe", methods=["POST"])
def transcribe_audio():
    if "audio" not in request.files:
        return jsonify({"error": "No audio file provided"})

    audio_file = request.files["audio"]
    source_lang = request.form.get("sourceLang", "auto").lower()  # audio source language selected by user
    target_lang = request.form.get("targetLang", "en").lower()  # translation target language

    # map from two-letter code to Whisper language label
    whisper_lang_map = {
        "en": "english",
        "hi": "hindi",
        "ta": "tamil"
    }
    translator_supported = {"en", "hi", "ta"}

    whisper_src_lang = whisper_lang_map.get(source_lang) if source_lang != "auto" else None
    translator_target = target_lang if target_lang in translator_supported else "en"

    # Set readable names
    source_name = "Auto Detect" if source_lang == "auto" else {"en": "English", "hi": "Hindi", "ta": "Tamil"}.get(source_lang, "Unknown")
    target_name = {"en": "English", "hi": "Hindi", "ta": "Tamil"}.get(translator_target, "English")

    if not os.path.exists("temp"):
        os.makedirs("temp")

    file_path = os.path.join("temp", audio_file.filename)
    audio_file.save(file_path)

    base = os.path.splitext(file_path)[0]
    source_wav = f"{base}_input.wav"
    denoised_path = f"{base}_denoised.wav"

    # Convert non-WAV to WAV if needed using ffmpeg (safe for mp4, mp3, etc.)
    ext = os.path.splitext(file_path)[1].lower()
    if ext != ".wav":
        try:
            subprocess.run([
                "ffmpeg", "-y", "-i", file_path,
                source_wav
            ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            audio_source_path = source_wav
        except Exception as conv_err:
            return jsonify({"error": f"FFmpeg conversion failed: {conv_err}"})
    else:
        audio_source_path = file_path

    try:
        # 1️⃣ Load audio (librosa supports many formats via ffmpeg path)
        y, sr = librosa.load(audio_source_path, sr=None)

        # 2️⃣ Apply noise reduction
        y_denoised = nr.reduce_noise(y=y, sr=sr)
        sf.write(denoised_path, y_denoised, sr)

        # 3️⃣ Transcribe using Whisper (use source language if chosen)
        if whisper_src_lang:
            result = model.transcribe(denoised_path, language=whisper_src_lang)
        else:
            result = model.transcribe(denoised_path)

        text = result.get("text", "").strip()
        detected_lang = result.get("language", "unknown")

        # 4️⃣ Translate text to selected target language if different
        if text and detected_lang != translator_target:
            try:
                translated_text = GoogleTranslator(source=detected_lang, target=translator_target).translate(text)
            except Exception as translate_err:
                translated_text = text
                print("Translation failed:", translate_err)
        else:
            translated_text = text

        # 5️⃣ Calculate dummy WER for demo
        reference = "this is a test"
        error = wer(reference, text)

        return jsonify({
            "selected_source_language": source_name,
            "selected_target_language": target_name,
            "detected_language": detected_lang,
            "original_text": text,
            "translated_text": translated_text,
            "wer": round(error, 2)
        })

    except Exception as e:
        return jsonify({"error": str(e)})

    finally:
        # 6️⃣ Clean up files safely
        for f in [file_path, source_wav, denoised_path]:
            try:
                if os.path.exists(f):
                    os.remove(f)
            except PermissionError:
                print(f"Could not delete {f}, it is being used by another process.")

if __name__ == "__main__":
    print("Starting server...")
    app.run(debug=True)