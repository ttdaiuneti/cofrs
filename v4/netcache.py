"""v4: local cache for the UCI/GitHub files read by the loaders (a hung HTTPS read stopped the first v4 run).
pandas.read_csv on an http(s) URL reads data_cache/<sha1 of URL> instead, downloading it once with a timeout."""
import hashlib, os, time, urllib.request
import pandas as pd
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_cache")
os.makedirs(CACHE, exist_ok=True)
_orig = pd.read_csv


def _local(url):
    fn = os.path.join(CACHE, hashlib.sha1(url.encode()).hexdigest() + ".data")
    if not os.path.exists(fn):
        for attempt in range(5):
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    data = r.read()
                open(fn + ".tmp", "wb").write(data); os.replace(fn + ".tmp", fn)
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(5)
    return fn


def read_csv(path, *a, **k):
    if isinstance(path, str) and path.startswith(("http://", "https://")):
        path = _local(path)
    return _orig(path, *a, **k)


if pd.read_csv is not read_csv and getattr(pd.read_csv, "__name__", "") != "read_csv_cached":
    read_csv.__name__ = "read_csv_cached"
    pd.read_csv = read_csv
