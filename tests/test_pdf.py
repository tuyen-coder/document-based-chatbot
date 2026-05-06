from pathlib import Path

from reportlab.pdfgen import canvas

from chatbotai.pdf import extract_pdf_text


def test_extract_pdf_text_reads_pages(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    document = canvas.Canvas(str(pdf_path))
    document.drawString(72, 720, "First page answer context.")
    document.showPage()
    document.drawString(72, 720, "Second page details.")
    document.save()

    pages = extract_pdf_text(pdf_path)

    assert [page.page_number for page in pages] == [1, 2]
    assert "First page answer context." in pages[0].text
    assert "Second page details." in pages[1].text
