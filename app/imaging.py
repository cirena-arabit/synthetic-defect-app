"""Small image helpers shared by the pipeline (PIL <-> OpenCV, loading, encoding)."""
from __future__ import annotations

import base64
import hashlib
import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


def load_upright(path: Path) -> np.ndarray:
    """Open a photo, apply the phone's rotation flag, drop metadata. Returns BGR uint8."""
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


_HASHES: dict = {}


def file_hash(path: Path) -> str:
    """Content hash (remembered per path + size + modified time, so it's cheap to repeat)."""
    st = Path(path).stat()
    key = (str(path), st.st_size, st.st_mtime_ns)
    if key not in _HASHES:
        _HASHES[key] = hashlib.sha1(Path(path).read_bytes()).hexdigest()
    return _HASHES[key]


def scale_to(img: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return img, s


def encode(img: np.ndarray, fmt: str = ".jpg", quality: int = 92) -> bytes:
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if fmt == ".jpg" else []
    ok, buf = cv2.imencode(fmt, img, params)
    if not ok:
        raise RuntimeError("image encoding failed")
    return buf.tobytes()


def data_url(img: np.ndarray, fmt: str = ".jpg") -> str:
    mime = "image/jpeg" if fmt == ".jpg" else "image/png"
    return f"data:{mime};base64," + base64.b64encode(encode(img, fmt)).decode("ascii")


def decode(data: bytes) -> np.ndarray:
    im = Image.open(io.BytesIO(data)).convert("RGB")
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def save_jpg(path: Path, img: np.ndarray, quality: int = 95) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encode(img, ".jpg", quality))


def save_png(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encode(img, ".png"))
