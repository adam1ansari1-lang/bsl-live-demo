"""
Download the BSL sign clips used by the demo from BSL SignBank (UCL).

    py download_signs.py

Clips are saved to ./signs/WORD.mp4. They are NOT included in this repo:
the videos belong to BSL SignBank (https://bslsignbank.ucl.ac.uk) - check
their terms before sharing or using them publicly.
"""
import os
import re
import time
from urllib.parse import quote

import requests

BASE = "https://bslsignbank.ucl.ac.uk"
OUT_DIR = "signs"

WORDS = [
    "good", "morning", "everyone", "today", "we", "learn", "force", "push",
    "pull", "down", "pull down", "drop", "pen", "fall", "floor", "why", "because",
    "earth", "very", "big", "strong", "moon", "small", "weak", "keep", "go",
    "around", "sun", "without", "float", "remember", "thing", "ground",
    "question", "me", "if", "you", "world", "high",
]

session = requests.Session()
session.headers["User-Agent"] = "Student demo project (personal, non-commercial)"


def video_url(word):
    r = session.get(f"{BASE}/dictionary/words/{quote(word)}-1.html", timeout=20)
    if r.status_code != 200:
        return None
    m = re.search(r"/video/iframe/(\d+)/", r.text)
    if not m:
        return None
    r = session.get(f"{BASE}/video/iframe/{m.group(1)}/", timeout=20)
    m = re.search(r"""(/media/[^"'\s>]+\.mp4)""", r.text)
    return BASE + m.group(1) if m else None


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    missing = []
    for word in WORDS:
        out = os.path.join(OUT_DIR, f"{word.upper()}.mp4")
        if os.path.exists(out):
            continue
        try:
            url = video_url(word)
            if not url:
                missing.append(word)
                print(f"missing {word}")
                continue
            data = session.get(url, timeout=60)
            data.raise_for_status()
            with open(out, "wb") as f:
                f.write(data.content)
            print(f"ok      {word}")
        except requests.RequestException as e:
            missing.append(word)
            print(f"error   {word}: {e}")
        time.sleep(1)  # be polite to the server
    print("\nDone." + (f" Missing: {', '.join(missing)}" if missing else ""))


if __name__ == "__main__":
    main()
