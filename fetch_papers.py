"""
fetch_papers.py — download a handful of arXiv PDFs into ./papers

Usage:
    python fetch_papers.py "tabular deep learning" 12
    python fetch_papers.py "retrieval augmented generation" 15

If this fails (network/firewall), just drop any PDFs into ./papers/ manually —
build_index.py reads whatever is in that folder.
"""
import os
import sys
import re
import time
import xml.etree.ElementTree as ET
import requests

PAPERS_DIR = os.path.join(os.path.dirname(__file__), "papers")
ARXIV_API = "http://export.arxiv.org/api/query"
ATOM = "{http://www.w3.org/2005/Atom}"


def safe_name(arxiv_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", arxiv_id)


def fetch(query: str, count: int) -> None:
    os.makedirs(PAPERS_DIR, exist_ok=True)
    params = {
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": count,
        "sortBy": "relevance",
    }
    print(f"Querying arXiv for: {query!r} (up to {count} papers)")
    resp = requests.get(ARXIV_API, params=params, timeout=30)
    resp.raise_for_status()
    root = ET.fromstring(resp.text)

    entries = root.findall(f"{ATOM}entry")
    if not entries:
        print("No results. Try a different query, or drop PDFs into ./papers manually.")
        return

    downloaded = 0
    for entry in entries:
        title = (entry.findtext(f"{ATOM}title") or "untitled").strip().replace("\n", " ")
        arxiv_url = entry.findtext(f"{ATOM}id") or ""
        arxiv_id = arxiv_url.rstrip("/").split("/")[-1]
        pdf_url = None
        for link in entry.findall(f"{ATOM}link"):
            if link.get("title") == "pdf" or link.get("type") == "application/pdf":
                pdf_url = link.get("href")
                break
        if not pdf_url:
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"

        out_path = os.path.join(PAPERS_DIR, f"{safe_name(arxiv_id)}.pdf")
        if os.path.exists(out_path):
            print(f"  skip (exists): {arxiv_id}")
            downloaded += 1
            continue
        try:
            pdf = requests.get(pdf_url, timeout=60)
            pdf.raise_for_status()
            with open(out_path, "wb") as f:
                f.write(pdf.content)
            downloaded += 1
            print(f"  saved: {arxiv_id}  —  {title[:70]}")
            time.sleep(1)  # be polite to arXiv
        except Exception as e:
            print(f"  FAILED {arxiv_id}: {e}")

    print(f"\nDone. {downloaded} PDF(s) in {PAPERS_DIR}")


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "tabular deep learning"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    fetch(q, n)
