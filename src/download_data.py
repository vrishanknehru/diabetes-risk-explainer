"""Step 1: collect the raw data.

Pima Indians Diabetes comes from OpenML (dataset 37). NHANES 2005-2016 comes from
the US CDC. Files already on disk are not downloaded again.

Run:  python -m src.download_data
"""
import hashlib
import json
import urllib.request

from src import config

OPENML_META = "https://www.openml.org/api/v1/json/data/37"
CDC_URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}_{suffix}.xpt"
HEADERS = {"User-Agent": "diabetes-risk-student-project/1.0"}


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def save(url: str, path) -> dict:
    if not path.exists():
        data = fetch(url)
        if data[:200].lstrip().lower().startswith((b"<!doctype", b"<html")):
            raise RuntimeError(f"{url} returned a web page instead of a data file")
        path.write_bytes(data)
        print(f"downloaded {path.name} ({len(data) / 1e6:.2f} MB)")
    data = path.read_bytes()
    return {
        "file": path.name,
        "url": url,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def main() -> None:
    meta = json.loads(fetch(OPENML_META))["data_set_description"]
    manifest = [save(meta["url"], config.RAW_DIR / "pima_diabetes.arff")]
    for year, suffix in config.NHANES_CYCLES:
        for name in config.NHANES_FILES:
            url = CDC_URL.format(year=year, name=name, suffix=suffix)
            manifest.append(save(url, config.RAW_DIR / f"{name}_{suffix}.xpt"))
    (config.RESULT_DIR / "data_manifest.json").write_text(json.dumps(manifest, indent=2))
    total = sum(item["bytes"] for item in manifest) / 1e6
    print(f"{len(manifest)} files ready, {total:.1f} MB")


if __name__ == "__main__":
    main()
