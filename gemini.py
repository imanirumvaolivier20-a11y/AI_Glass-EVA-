"""
EVA Smart Glasses Backend — Gemini Vision & Audio Bridge (Flask)
----------------------------------------------------------------
Handles:
1. ESP32-CAM frame capturing over local Wi-Fi.
2. Voice input recording via PC Microphone.
3. Multimodal visual analysis via Google GenAI.
4. Text-To-Speech (TTS) conversion to 16kHz 8-bit PCM WAV for ESP32 DAC playback.
"""

import os
import io
import time
import cv2
import requests
import numpy as np
import speech_recognition as sr
from flask import Flask, send_file, jsonify
from gtts import gTTS
from pydub import AudioSegment
from google import genai
from google.genai import types

# ---------------- CONFIGURATION ----------------
# API Key setup (Reads from environment variable or direct string)
API_KEY = os.environ.get("GEMINI_API_KEY", "PASTE_YOUR_KEY_HERE")

# IP Address of your ESP32-CAM on the local network
ESP32_CAM_IP = "172.16.157.109"

# Exact model string from your verified API model list
MODEL_NAME = "models/gemini-2.5-flash"

# ---------------- INITIALIZATION ----------------
client = genai.Client(api_key=API_KEY)
recognizer = sr.Recognizer()
app = Flask(__name__)

# Global storage for single voice query capture
latest_voice_query = "Describe what you see."


def generate_pcm_wav(text_prompt: str) -> io.BytesIO:
    """
    Converts input text to speech (MP3) via gTTS, then converts it into
    a 16kHz, 8-bit Unsigned Mono WAV audio stream compatible with the ESP32 DAC.
    """
    print(f"[TTS] Generating audio for: '{text_prompt}'")
    tts = gTTS(text=text_prompt, lang='en')
    mp3_fp = io.BytesIO()
    tts.write_to_fp(mp3_fp)
    mp3_fp.seek(0)
    
    # Convert MP3 to 16kHz, 8-bit, 1-channel PCM WAV
    audio = AudioSegment.from_file(mp3_fp, format="mp3")
    audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(1)
    
    wav_fp = io.BytesIO()
    audio.export(wav_fp, format="wav")
    wav_fp.seek(0)
    return wav_fp


def get_cam_frame():
    """Fetches a JPEG snapshot frame from the ESP32-CAM web server."""
    capture_url = f"http://{ESP32_CAM_IP}/capture"
    try:
        resp = requests.get(capture_url, timeout=5)
        resp.raise_for_status()
        
        img_array = np.frombuffer(resp.content, dtype=np.uint8)
        frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        return frame
    except Exception as e:
        print(f"[!] Camera Fetch Error ({capture_url}): {e}")
        return None


def ask_gemini(frame, prompt_text: str) -> str:
    """Sends image frame + textual prompt to Gemini with auto-retry on 429 rate limits."""
    ok, buffer = cv2.imencode(".jpg", frame)
    if not ok:
        return "Failed to process image frame."

    image_part = types.Part.from_bytes(data=buffer.tobytes(), mime_type="image/jpeg")
    
    system_instructions = (
        "You are an AI visual assistant built into smart glasses for a visually impaired person. "
        "Provide extremely concise responses in EXACTLY 1 short sentence (15 words max). "
        "Focus only on key hazards or main objects directly ahead."
    )
    
    full_prompt = f"{system_instructions}\nUser Query: {prompt_text}"

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=[full_prompt, image_part],
            )
            return response.text.strip()
        except Exception as e:
            if "429" in str(e) and attempt < 2:
                print(f"[!] Rate limit hit on {MODEL_NAME}. Retrying in 5 seconds... (Attempt {attempt + 1}/3)")
                time.sleep(5)
            else:
                raise e


# ---------------- API ROUTE HANDLERS ----------------

@app.route("/audio/ready", methods=["GET"])
def audio_ready():
    """Provides prompt audio: 'Assistant ready, Ask a question'"""
    print("\n[+] Route Triggered: /audio/ready")
    return send_file(
        generate_pcm_wav("Assistant ready, Ask a question"), 
        mimetype="audio/wav"
    )


@app.route("/audio/sent", methods=["GET"])
def audio_sent():
    """Provides prompt audio: 'Question sent, please wait'"""
    print("\n[+] Route Triggered: /audio/sent")
    return send_file(
        generate_pcm_wav("Question sent, please wait"), 
        mimetype="audio/wav"
    )


@app.route("/action/describe", methods=["GET"])
def action_describe():
    """Single-press handler: Auto-describes current camera frame."""
    print("\n[+] Action: Single Press Received (Auto-Describe Environment)")
    
    frame = get_cam_frame()
    if frame is None:
        print("[!] Error: ESP32-CAM frame capture failed.")
        return send_file(
            generate_pcm_wav("Camera connection failed. Check camera power and network."), 
            mimetype="audio/wav"
        )
    
    print("[+] Camera frame captured successfully. Querying Gemini...")
    try:
        answer = ask_gemini(frame, "Describe the environment around me.")
        print(f"[+] Gemini Answer: {answer}")
        return send_file(generate_pcm_wav(answer), mimetype="audio/wav")
    except Exception as e:
        print(f"[!] Gemini Request Error: {e}")
        return send_file(
            generate_pcm_wav("Sorry, I had trouble processing the visual scene."), 
            mimetype="audio/wav"
        )


@app.route("/action/listen", methods=["GET"])
def action_listen():
    """Double-press part 1: Listens to voice query via PC Microphone."""
    global latest_voice_query
    print("\n[+] Action: Listening for spoken question via PC microphone...")
    
    with sr.Microphone() as source:
        recognizer.adjust_for_ambient_noise(source, duration=0.3)
        try:
            audio = recognizer.listen(source, timeout=6, phrase_time_limit=8)
            latest_voice_query = recognizer.recognize_google(audio)
            print(f"[+] Transcribed Question: '{latest_voice_query}'")
            return jsonify({"status": "ok", "query": latest_voice_query})
        except sr.WaitTimeoutError:
            print("[!] Listening timed out. Defaulting query.")
            latest_voice_query = "Describe what you see in front of me."
            return jsonify({"status": "timeout", "query": latest_voice_query})
        except Exception as e:
            print(f"[!] Speech Recognition Error: {e}")
            latest_voice_query = "Describe what you see in front of me."
            return jsonify({"status": "error", "query": latest_voice_query})


@app.route("/action/process_voice", methods=["GET"])
def process_voice():
    """Double-press part 2: Queries Gemini with user's voice prompt + fresh camera frame."""
    global latest_voice_query
    print(f"\n[+] Action: Processing custom query -> '{latest_voice_query}'")
    
    frame = get_cam_frame()
    if frame is None:
        print("[!] Error: ESP32-CAM frame capture failed.")
        return send_file(
            generate_pcm_wav("Camera connection failed."), 
            mimetype="audio/wav"
        )
    
    print("[+] Camera frame captured. Sending query to Gemini...")
    try:
        answer = ask_gemini(frame, latest_voice_query)
        print(f"[+] Gemini Answer: {answer}")
        return send_file(generate_pcm_wav(answer), mimetype="audio/wav")
    except Exception as e:
        print(f"[!] Gemini Request Error: {e}")
        return send_file(
            generate_pcm_wav("Sorry, I could not process your question."), 
            mimetype="audio/wav"
        )


if __name__ == "__main__":
    if API_KEY == "PASTE_YOUR_KEY_HERE":
        print("\n⚠️ WARNING: Remember to set your GEMINI_API_KEY environment variable or direct string!\n")
    
    print(f"[*] Starting EVA Smart Glasses Server...")
    print(f"[*] Configured ESP32-CAM Target IP: {ESP32_CAM_IP}")
    print(f"[*] Configured Gemini Model: {MODEL_NAME}")
    app.run(host="0.0.0.0", port=5000, debug=False)