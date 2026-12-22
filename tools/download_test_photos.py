"""
Download a random sample of camera-trap photos from Cloudinary for model testing.
Read-only: it lists and downloads, and never changes or deletes anything.

Set these environment variables first (never commit them):
    CLOUDINARY_CLOUD_NAME, CLOUDINARY_API_KEY, CLOUDINARY_API_SECRET

    python download_test_photos.py --out ../../test-photos --count 400

About half the sample is taken from night hours, based on upload time.
"""
import argparse
import base64
import json
import os
import random
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path


def list_photos(cloud, auth, prefix):
    cursor = None
    while True:
        params = {"prefix": prefix, "max_results": 500}
        if cursor:
            params["next_cursor"] = cursor
        url = f"https://api.cloudinary.com/v1_1/{cloud}/resources/image/upload?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers={"Authorization": f"Basic {auth}"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            page = json.load(resp)
        yield from page["resources"]
        cursor = page.get("next_cursor")
        if not cursor:
            return


def pick(photos, count, tz_hours):
    def is_night(photo):
        utc = datetime.strptime(photo["created_at"], "%Y-%m-%dT%H:%M:%SZ")
        hour = (utc + timedelta(hours=tz_hours)).hour
        return hour >= 18 or hour < 6

    random.seed(0)  # same photos every run
    random.shuffle(photos)
    night = [p for p in photos if is_night(p)]
    day = [p for p in photos if not is_night(p)]
    n_night = min(len(night), max(count // 2, count - len(day)))
    return [("night", p) for p in night[:n_night]] + [("day", p) for p in day[:count - n_night]]


def main():
    ap = argparse.ArgumentParser(description="Download sample camera-trap photos from Cloudinary (read-only).")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--count", type=int, default=400)
    ap.add_argument("--prefix", default="camera-traps/")
    ap.add_argument("--tz-hours", type=float, default=5.5, help="camera local time offset from UTC")
    args = ap.parse_args()

    names = ("CLOUDINARY_CLOUD_NAME", "CLOUDINARY_API_KEY", "CLOUDINARY_API_SECRET")
    missing = [n for n in names if not os.getenv(n)]
    if missing:
        sys.exit("Missing environment variables: " + ", ".join(missing))
    cloud, key, secret = (os.environ[n] for n in names)
    auth = base64.b64encode(f"{key}:{secret}".encode()).decode()

    photos = list(list_photos(cloud, auth, args.prefix))
    chosen = pick(photos, args.count, args.tz_hours)
    print(f"Found {len(photos)} photos, downloading {len(chosen)}")

    def fetch(item):
        period, photo = item
        name = photo["public_id"].replace("/", "__") + "." + photo["format"]
        target = args.out / period / name
        if target.exists():
            return True
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            with urllib.request.urlopen(photo["secure_url"], timeout=60) as resp:
                data = resp.read()
            target.write_bytes(data)
            return True
        except OSError as exc:
            print(f"Failed: {name}: {exc}")
            return False

    with ThreadPoolExecutor(6) as pool:
        done = sum(pool.map(fetch, chosen))
    print(f"Saved {done} of {len(chosen)} photos to {args.out.resolve()}")


if __name__ == "__main__":
    main()
