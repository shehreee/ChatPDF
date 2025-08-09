# utils.py
from typing import List
import PyPDF2
from io import BytesIO

def extract_text_from_pdf(file_obj) -> List[str]:
    """
    Accepts a Streamlit uploaded file or file-like object and returns a list of page texts.
    """
    if hasattr(file_obj, "read"):
        raw = file_obj.read()
    else:
        with open(file_obj, "rb") as f:
            raw = f.read()
    reader = PyPDF2.PdfReader(BytesIO(raw))
    pages = []
    for p in reader.pages:
        try:
            pages.append(p.extract_text() or "")
        except Exception:
            pages.append("")
    return pages
