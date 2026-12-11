
import io
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import fitz
import pytesseract
from PIL import Image
from docx import Document


# Tesseract OCR executable
# Change this path if Tesseract is installed elsewhere.
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

if os.path.exists(TESSERACT_PATH):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH


def extract_pdf(file_bytes):
    """Extract text from PDF, using OCR for scanned pages."""
    extracted = []

    with fitz.open(stream=file_bytes, filetype="pdf") as pdf:
        for page in pdf:
            text = page.get_text("text").strip()

            if not text:
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
                image = Image.open(io.BytesIO(pix.tobytes("png")))
                text = pytesseract.image_to_string(image).strip()

            if text:
                extracted.append(text)

    return "\n\n".join(extracted)


def extract_docx(file_bytes):
    """Extract paragraphs and tables from DOCX."""
    document = Document(io.BytesIO(file_bytes))
    parts = []

    for paragraph in document.paragraphs:
        if paragraph.text.strip():
            parts.append(paragraph.text.strip())

    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            parts.append(" | ".join(cells))

    return "\n".join(parts)


def extract_doc(file_bytes):
    """Convert legacy DOC to DOCX using LibreOffice."""
    soffice = shutil.which("soffice")

    if not soffice:
        raise RuntimeError(
            "LibreOffice is required to extract legacy .doc files. "
            "Please install LibreOffice."
        )

    with tempfile.TemporaryDirectory() as temp_dir:
        input_path = Path(temp_dir) / "document.doc"
        input_path.write_bytes(file_bytes)

        result = subprocess.run(
            [
                soffice,
                "--headless",
                "--convert-to",
                "docx",
                "--outdir",
                temp_dir,
                str(input_path),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )

        converted_path = Path(temp_dir) / "document.docx"

        if result.returncode != 0 or not converted_path.exists():
            raise RuntimeError("Could not convert the DOC document.")

        return extract_docx(converted_path.read_bytes())


def extract_image(file_bytes):
    """Extract text from an image using OCR."""
    try:
        image = Image.open(io.BytesIO(file_bytes))
        return pytesseract.image_to_string(image).strip()
    except pytesseract.TesseractNotFoundError:
        raise RuntimeError(
            "Tesseract OCR is not installed or its executable path is incorrect."
        )


def extract_text(filename, file_bytes):
    """Select the correct extraction method based on file extension."""
    extension = Path(filename).suffix.lower()

    if extension == ".pdf":
        return extract_pdf(file_bytes)

    elif extension == ".docx":
        return extract_docx(file_bytes)

    elif extension == ".doc":
        return extract_doc(file_bytes)

    elif extension in [".png", ".jpg", ".jpeg", ".webp"]:
        return extract_image(file_bytes)

    else:
        raise ValueError("Unsupported file format.")
