
from pathlib import Path
import urllib.request
import hashlib
import os

url = "https://download.pytorch.org/models/densenet121-a639ec97.pth"

cache_dir = Path.home() / ".cache" / "torch" / "hub" / "checkpoints"
cache_dir.mkdir(parents=True, exist_ok=True)

final_path = cache_dir / "densenet121-a639ec97.pth"
temp_path = cache_dir / "densenet121_download.tmp"

expected_hash = "a639ec97"

print("Downloading DenseNet121 weights...")

try:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0"}
    )

    sha256 = hashlib.sha256()
    total = 0

    with urllib.request.urlopen(request, timeout=60) as response:
        with open(temp_path, "wb") as f:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                sha256.update(chunk)
                total += len(chunk)

    actual_hash = sha256.hexdigest()

    print("Downloaded size:", round(total / 1024 / 1024, 2), "MB")
    print("SHA256:", actual_hash)

    if not actual_hash.startswith(expected_hash):
        temp_path.unlink(missing_ok=True)
        raise ValueError("Downloaded file hash is invalid.")

    os.replace(temp_path, final_path)

    print("\nSUCCESS: Official weights verified and saved.")
    print("Saved to:", final_path)

except Exception as e:
    temp_path.unlink(missing_ok=True)
    print("\nDOWNLOAD FAILED:", str(e))
