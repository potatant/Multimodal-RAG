"""
Quick diagnostic script — run this to identify exactly what is failing.
Usage: python scripts/diagnose.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

print("=" * 60)
print("STEP 1: Basic imports")
print("=" * 60)
try:
    import arxiv
    print(f"  arxiv        OK  (version {arxiv.__version__})")
except Exception as e:
    print(f"  arxiv        FAIL: {e}")

try:
    import requests
    print(f"  requests     OK  (version {requests.__version__})")
except Exception as e:
    print(f"  requests     FAIL: {e}")

try:
    import certifi
    print(f"  certifi      OK  ({certifi.where()})")
except Exception as e:
    print(f"  certifi      FAIL (not installed) — run: pip install certifi")

print()
print("=" * 60)
print("STEP 2: ArXiv metadata search (simple query, no category filter)")
print("=" * 60)
try:
    client = arxiv.Client(page_size=5, delay_seconds=2.0, num_retries=2)
    search = arxiv.Search(query="attention is all you need", max_results=3)
    results = []
    for r in client.results(search):
        results.append(r)
        print(f"  Found: [{r.get_short_id()}] {r.title[:60]}")
    print(f"  Total found: {len(results)}")
except Exception as e:
    print(f"  FAIL: {e}")
    print("  --> ArXiv API is unreachable. Check your internet/proxy settings.")

print()
print("=" * 60)
print("STEP 3: PDF download via requests + certifi")
print("=" * 60)
try:
    import certifi
    ssl_verify = certifi.where()
except ImportError:
    ssl_verify = True

test_url = "https://arxiv.org/pdf/1706.03762.pdf"   # Attention is All You Need
out_path = "data/raw/_test_download.pdf"
os.makedirs("data/raw", exist_ok=True)

try:
    import requests
    resp = requests.get(test_url, verify=ssl_verify, timeout=30, stream=True)
    resp.raise_for_status()
    size = 0
    with open(out_path, "wb") as f:
        for chunk in resp.iter_content(8192):
            f.write(chunk)
            size += len(chunk)
    print(f"  requests+certifi   OK  ({size // 1024} KB downloaded)")
    os.remove(out_path)
except Exception as e:
    print(f"  requests+certifi   FAIL: {e}")
    print()
    print("  Trying with verify=False (ARXIV_SKIP_SSL mode)...")
    try:
        import urllib3
        urllib3.disable_warnings()
        resp = requests.get(test_url, verify=False, timeout=30, stream=True)
        resp.raise_for_status()
        size = 0
        with open(out_path, "wb") as f:
            for chunk in resp.iter_content(8192):
                f.write(chunk)
                size += len(chunk)
        print(f"  verify=False       OK  ({size // 1024} KB downloaded)")
        print()
        print("  ACTION NEEDED: Run with:  set ARXIV_SKIP_SSL=1")
        os.remove(out_path)
    except Exception as e2:
        print(f"  verify=False       FAIL: {e2}")
        print()
        print("  --> No internet access or arxiv.org is blocked.")
        print("  --> Consider downloading PDFs manually and placing them in data/raw/")

print()
print("=" * 60)
print("STEP 4: Environment")
print("=" * 60)
import platform
print(f"  Python:  {sys.version.split()[0]}")
print(f"  OS:      {platform.system()} {platform.release()}")
print(f"  ARXIV_SKIP_SSL env: {os.environ.get('ARXIV_SKIP_SSL', '(not set)')}")
key = os.environ.get("OPENAI_API_KEY", "")
print(f"  OPENAI_API_KEY:     {'SET (' + key[:8] + '...)' if key else 'NOT SET'}")
print("=" * 60)
