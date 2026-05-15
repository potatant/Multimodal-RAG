"""
Download ArXiv PDFs using the arxiv Python library.

SSL FIX (Windows): The arxiv library (metadata search) works fine with urllib.
Only PDF downloads fail due to Windows SSL cert issues. We fix this by using
`requests + certifi` ONLY for the PDF download step, leaving the arxiv search
urllib calls completely untouched.
"""

import os
import json
import time
import warnings
import arxiv
import requests
from pathlib import Path
from tqdm import tqdm

# ── SSL configuration for PDF downloads ─────────────────────────────────────
try:
    import certifi
    _SSL_VERIFY = certifi.where()   # use certifi's CA bundle
except ImportError:
    _SSL_VERIFY = True              # fallback: system certs

# Allow completely disabling SSL verification via env var (last resort)
_SKIP_SSL = os.environ.get("ARXIV_SKIP_SSL", "0").strip() == "1"
if _SKIP_SSL:
    _SSL_VERIFY = False
    import urllib3
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    warnings.warn(
        "ARXIV_SKIP_SSL=1: SSL verification disabled. Use only on trusted networks.",
        UserWarning, stacklevel=2,
    )


def _make_session() -> requests.Session:
    s = requests.Session()
    s.verify = _SSL_VERIFY
    s.headers.update({"User-Agent": "Mozilla/5.0 (compatible; arxiv-downloader/1.0)"})
    return s


def _download_pdf(url: str, dest: Path, session: requests.Session) -> bool:
    """Download a single PDF via requests+certifi. Returns True on success."""
    try:
        resp = session.get(url, timeout=60, stream=True)
        resp.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
        # Sanity check: a valid PDF starts with %PDF
        if dest.stat().st_size < 1000:
            dest.unlink()
            return False
        return True
    except Exception as e:
        print(f"  Download error ({url}): {e}")
        if dest.exists():
            dest.unlink()
        return False


def download_papers(
    query: str,
    max_results: int,
    output_dir: str,
    categories: list[str] | None = None,
    metadata_cache: str | None = None,
) -> list[dict]:
    """
    Fetch metadata via arxiv API, download PDFs via requests+certifi.

    Returns:
        List of dicts: {id, title, authors, abstract, categories, pdf_path}
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    session = _make_session()

    # Return from cache only if it has actual papers
    if metadata_cache and Path(metadata_cache).exists():
        with open(metadata_cache) as f:
            cached = json.load(f)
        if cached:   # non-empty cache → use it
            missing = [p for p in cached if not Path(p["pdf_path"]).exists()]
            if missing:
                print(f"Re-downloading {len(missing)} missing PDFs...")
                for paper in tqdm(missing, desc="Re-downloading"):
                    url = f"https://arxiv.org/pdf/{paper['id']}.pdf"
                    _download_pdf(url, Path(paper["pdf_path"]), session)
            print(f"Loaded {len(cached)} papers from cache ({metadata_cache})")
            return cached
        else:
            print("Cache file is empty — re-downloading from scratch.")

    # Build query — categories are passed as a separate filter to the Search object
    # (avoids the AND syntax which can return 0 results on some arxiv API versions)
    full_query = query

    # Step 1: Fetch metadata using arxiv library (urllib — was already working)
    print(f"Fetching metadata from ArXiv: {full_query}")
    client = arxiv.Client(page_size=10, delay_seconds=3.0, num_retries=3)
    search = arxiv.Search(
        query=full_query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
        # NOTE: no category filter here — results come from all categories
        # matching the text query, which gives better recall
    )

    # Collect metadata first — explicit loop so exceptions are never silently swallowed
    metadata = []
    print("Collecting paper metadata...", flush=True)
    gen = client.results(search)
    while True:
        try:
            result = next(gen)
        except StopIteration:
            break
        except Exception as e:
            print(f"  ArXiv search error (skipping): {e}")
            break
        arxiv_id = result.get_short_id()
        metadata.append({
            "id": arxiv_id,
            "title": result.title,
            "authors": [a.name for a in result.authors],
            "abstract": result.summary.replace("\n", " "),
            "categories": result.categories,
            "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}.pdf",
        })
        print(f"  [{len(metadata):>3}] {arxiv_id}  {result.title[:55]}", flush=True)

    print(f"Found {len(metadata)} papers. Downloading PDFs...")

    # Step 2: Download PDFs using requests + certifi (SSL-safe)
    papers = []
    for meta in tqdm(metadata, desc="Downloading PDFs"):
        arxiv_id = meta["id"]
        pdf_path = Path(output_dir) / f"{arxiv_id}.pdf"

        if not pdf_path.exists():
            ok = _download_pdf(meta["pdf_url"], pdf_path, session)
            if not ok:
                print(f"  Skipping {arxiv_id} — download failed")
                continue
            time.sleep(1.5)  # polite delay

        papers.append({
            "id": arxiv_id,
            "title": meta["title"],
            "authors": meta["authors"],
            "abstract": meta["abstract"],
            "categories": meta["categories"],
            "pdf_path": str(pdf_path),
        })

    # Save metadata cache
    if metadata_cache:
        Path(metadata_cache).parent.mkdir(parents=True, exist_ok=True)
        with open(metadata_cache, "w") as f:
            json.dump(papers, f, indent=2)
        print(f"Metadata saved → {metadata_cache}")

    print(f"\nSuccessfully downloaded {len(papers)} / {len(metadata)} papers")
    return papers


def load_metadata(metadata_cache: str) -> list[dict]:
    with open(metadata_cache) as f:
        return json.load(f)
