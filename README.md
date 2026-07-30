# EVA Smart Glasses — Hardware & Audio Extension

An AI-powered vision assistance system utilizing dual ESP32 microcontrollers, Google Gemini 3.5 Flash, and a physical trigger system.

---

## 🛠 Hardware Configuration

1. **ESP32-CAM:** Stream snapshots over Wi-Fi.
2. **Standard ESP32:** Manages physical push button, status beeps, and audio output.
3. **PAM8403 Amplifier:** Amplifies audio signal from ESP32 DAC (`GPIO25`) to drive an $8\ \Omega\ 0.5\text{W}$ speaker.

---

## 🔘 Button Controls

* **Single Press:** 
  1. Triggers long 2-second beep.
  2. Sends request to Gemini: *"Describe the environment."*
  3. Plays verbal answer through the $8\ \Omega$ speaker.
* **Double Press:** 
  1. Plays *"Assistant ready, Ask a question"*.
  2. Plays short beep prompt.
  3. Records question via PC mic.
  4. Plays *"Question sent, please wait"*.
  5. Plays Gemini response through the speaker.

---

## 🚀 Setup & Execution

1. **System Dependencies:**
   Install `ffmpeg` on your system (required by `pydub` for audio conversion).

2. **Python Dependencies:**
   ```bash
   pip install -r requirements.txt