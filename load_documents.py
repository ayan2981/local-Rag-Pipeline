"""
Document loading module using LangChain loaders.
Supports PDF, Image (with optional OCR), and Web article formats.
"""

import os
from typing import List
from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader
from langchain_core.documents import Document
from PIL import Image


def load_pdf_documents(pdf_paths: List[str]) -> List[Document]:
    """
    Upload PDF documents using LangChain's PyPDFLoader.

    Args:
        pdf_paths: List of file paths to PDF documents

    Returns:
        List of LangChain Document objects with page_content and metadata
    """
    all_documents = []

    for pdf_path in pdf_paths:
        try:
            print(f"Loading PDF: {pdf_path}")

            # Use LangChain's PyPDFLoader
            loader = PyPDFLoader(pdf_path)
            documents = loader.load()

            # Add source information to metadata
            for doc in documents:
                doc.metadata['source'] = os.path.basename(pdf_path)
                doc.metadata['type'] = 'pdf'

            all_documents.extend(documents)
            print(f"  ✓ Loaded {len(documents)} pages from {os.path.basename(pdf_path)}")

        except Exception as e:
            print(f"  ✗ Error loading {pdf_path}: {str(e)}")

    return all_documents


def load_image_documents(image_paths: List[str]) -> List[Document]:
    """
    Load image documents with optional OCR.

    This function attempts to extract text from images using pytesseract if available.
    If pytesseract is not installed, it creates a placeholder document.

    Args:
        image_paths: List of file paths to image files

    Returns:
        List of LangChain Document objects
    """
    all_documents = []

    # Try to import pytesseract for OCR
    try:
        import pytesseract
        ocr_available = True
    except ImportError:
        print("Warning: pytesseract not installed. Using placeholder text for images.")
        print("To enable OCR: pip install pytesseract (and install Tesseract OCR system dependency)")
        ocr_available = False

    for image_path in image_paths:
        try:
            print(f"Loading Image: {image_path}")

            # Open image with PIL
            image = Image.open(image_path)

            # Extract text using OCR if available
            if ocr_available:
                text = pytesseract.image_to_string(image)
                if not text.strip():
                    text = f"[Image: {os.path.basename(image_path)} - No text detected]"
                print(f"  ✓ Extracted {len(text)} characters via OCR")
            else:
                # Placeholder text if OCR not available
                text = f"[Image content from {os.path.basename(image_path)}]\n\n"
                text += "Note: OCR not available. Install pytesseract for text extraction."
                print(f"  ⚠ Using placeholder text (OCR not available)")

            # Create LangChain Document
            doc = Document(
                page_content=text,
                metadata={
                    'source': os.path.basename(image_path),
                    'type': 'image',
                    'ocr_available': ocr_available
                }
            )

            all_documents.append(doc)

        except Exception as e:
            print(f"  ✗ Error loading {image_path}: {str(e)}")

    return all_documents


def load_web_documents(urls: List[str]) -> List[Document]:
    """
    Load web articles using LangChain's WebBaseLoader.

    Args:
        urls: List of URLs to web articles

    Returns:
        List of LangChain Document objects
    """
    all_documents = []

    for url in urls:
        try:
            print(f"Loading Web Article: {url}")

            # Use LangChain's WebBaseLoader
            loader = WebBaseLoader([url])
            documents = loader.load()

            # Add type to metadata
            for doc in documents:
                doc.metadata['type'] = 'web'
                doc.metadata['url'] = url

            all_documents.extend(documents)
            print(f"  ✓ Loaded {len(documents)} document(s) from {url[:50]}...")

        except Exception as e:
            print(f"  ✗ Error loading {url}: {str(e)}")

    return all_documents


def load_all_documents(pdf_paths: List[str] = None,
                      image_paths: List[str] = None,
                      urls: List[str] = None) -> List[Document]:
    """
    Load documents from all supported formats and merge into single list.

    This is the main orchestrator function that calls all specific loaders
    and combines the results.

    Args:
        pdf_paths: List of PDF file paths
        image_paths: List of image file paths
        urls: List of web article URLs

    Returns:
        Combined list of all LangChain Document objects
    """
    pdf_paths = pdf_paths or []
    image_paths = image_paths or []
    urls = urls or []

    print("\n" + "="*60)
    print("LOADING DOCUMENTS")
    print("="*60)

    all_documents = []

    # Load PDFs
    if pdf_paths:
        print(f"\n📄 Loading {len(pdf_paths)} PDF(s)...")
        pdf_docs = load_pdf_documents(pdf_paths)
        all_documents.extend(pdf_docs)

    # Load Images
    if image_paths:
        print(f"\n🖼️  Loading {len(image_paths)} Image(s)...")
        image_docs = load_image_documents(image_paths)
        all_documents.extend(image_docs)

    # Load Web Articles
    if urls:
        print(f"\n🌐 Loading {len(urls)} Web Article(s)...")
        web_docs = load_web_documents(urls)
        all_documents.extend(web_docs)

    # Summary
    print("\n" + "="*60)
    print(f"SUMMARY: Loaded {len(all_documents)} total documents")
    print("="*60 + "\n")

    return all_documents
