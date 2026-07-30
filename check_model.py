import os
from google import genai

API_KEY = os.environ.get("GEMINI_API_KEY", "PASTE_YOUR_KEY_HERE")
client = genai.Client(api_key=API_KEY)

print("Listing available models for your API key...\n")
try:
    for m in client.models.list():
        # Prints model ID string (e.g. models/gemini-2.5-flash)
        print(f" - {m.name}")
except Exception as e:
    print(f"[!] Error listing models: {e}")