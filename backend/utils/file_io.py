from pathlib import Path
import tempfile


def _write_bytes_to_temp(content: bytes, suffix: str = ".pdf") -> Path:
    temp_dir = Path(tempfile.gettempdir())
    temp_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(content)
        return Path(tmp.name)


def save_uploaded_pdf(uploaded_file) -> Path:
    """Persist a sync uploaded PDF-like object to a temp file and return the path.

    For FastAPI's UploadFile, prefer reading bytes separately and using save_bytes_to_temp.
    """
    content = uploaded_file.read()
    if hasattr(content, "__await__"):
        raise TypeError("save_uploaded_pdf expects a synchronous file-like object.")
    if not isinstance(content, (bytes, bytearray)):
        raise TypeError("Uploaded content must be bytes.")
    return _write_bytes_to_temp(bytes(content), suffix=".pdf")


def save_bytes_to_temp(content: bytes, suffix: str = ".pdf") -> Path:
    """Persist raw bytes to a temp file and return the path."""
    return _write_bytes_to_temp(content, suffix=suffix)
