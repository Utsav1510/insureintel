from pdf_loader import load_pdf_text


PDF_PATH = "data/raw/documents/sample.pdf"


if __name__ == "__main__":
    pages = load_pdf_text(PDF_PATH)

    print(f"Loaded {len(pages)} pages")
    print("First page preview:")
    print(pages[0]["text"][:500])