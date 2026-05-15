"""
Quick Ollama diagnostic — run this to check if Ollama is reachable
and which models you have installed.

Usage: python scripts/check_ollama.py
"""
import requests
import json
import sys

OLLAMA_BASE = "http://localhost:11434"

print("=" * 55)
print("Ollama Diagnostic")
print("=" * 55)

# 1. Is Ollama running?
print("\n[1] Checking if Ollama server is running...")
try:
    r = requests.get(f"{OLLAMA_BASE}/", timeout=5)
    print(f"    ✓ Ollama is running  (status {r.status_code})")
except Exception as e:
    print(f"    ✗ Cannot reach Ollama at {OLLAMA_BASE}")
    print(f"      Error: {e}")
    print()
    print("  FIX: Open a new terminal and run:  ollama serve")
    print("       Then re-run this script.")
    sys.exit(1)

# 2. List installed models
print("\n[2] Installed models:")
try:
    r = requests.get(f"{OLLAMA_BASE}/api/tags", timeout=5)
    models = r.json().get("models", [])
    if models:
        for m in models:
            size_gb = m.get("size", 0) / 1e9
            print(f"    ✓ {m['name']}  ({size_gb:.1f} GB)")
    else:
        print("    ✗ No models installed!")
        print("      Run:  ollama pull llama3.2")
except Exception as e:
    print(f"    ✗ Could not list models: {e}")
    models = []

# 3. Test a quick generation
print("\n[3] Testing generation with llama3.2...")
model_names = [m["name"] for m in models]

# Find the right llama model name
llama_model = None
for candidate in ["llama3.2", "llama3.2:latest", "llama3.2:3b", "llama3.2:1b",
                  "llama3", "llama3:latest", "mistral", "mistral:latest"]:
    if any(candidate in m for m in model_names):
        llama_model = candidate
        break

if not llama_model and model_names:
    llama_model = model_names[0]   # use whatever is installed

if not llama_model:
    print("    ✗ No model available to test. Run:  ollama pull llama3.2")
else:
    print(f"    Using model: {llama_model}")
    try:
        # Use OpenAI-compatible endpoint (same as our app)
        from openai import OpenAI
        client = OpenAI(base_url=f"{OLLAMA_BASE}/v1", api_key="ollama")
        resp = client.chat.completions.create(
            model=llama_model,
            messages=[{"role": "user", "content": "Reply with exactly: OLLAMA_OK"}],
            max_tokens=20,
            temperature=0,
        )
        reply = resp.choices[0].message.content.strip()
        print(f"    ✓ Generation works! Response: {reply}")
        print(f"\n  ✅ Use this model name in configs/config.yaml:")
        print(f"       ollama_text_model: {llama_model}")
    except Exception as e:
        print(f"    ✗ Generation failed: {e}")

print("\n" + "=" * 55)
if model_names:
    print("Your installed models:", ", ".join(model_names))
print("=" * 55)
