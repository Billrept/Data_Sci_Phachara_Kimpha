"""
PDF Ingestion Module for 56-1 One Report Analysis.

This module handles:
1. Loading PDF documents
2. Smart filtering to keep only relevant pages
3. Text extraction with table-aware processing
"""
import re
from typing import List, Tuple, Optional
from pathlib import Path

try:
    from pypdf import PdfReader
except ImportError:
    from PyPDF2 import PdfReader

import pdfplumber
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import FINANCIAL_KEYWORDS, CHUNK_SIZE, CHUNK_OVERLAP


class SmartPDFLoader:
    """
    Smart PDF loader that filters pages based on financial keywords.
    
    Key Features:
    - Filters out irrelevant pages (e.g., glossary, appendix)
    - Extracts tables with structure preserved
    - Categorizes pages as 'financial' or 'narrative' for agent routing
    """
    
    def __init__(self, pdf_path: str, keywords: List[str] = None):
        self.pdf_path = Path(pdf_path)
        self.keywords = keywords or FINANCIAL_KEYWORDS
        
        if not self.pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
    
    def _page_contains_keywords(self, text: str) -> bool:
        """Check if page contains any of the target keywords."""
        text_lower = text.lower()
        return any(keyword.lower() in text_lower for keyword in self.keywords)
    
    def _categorize_page(self, text: str) -> str:
        """
        Categorize page content as 'financial' (tables/numbers) or 'narrative' (text).
        
        Returns:
            'financial' - Contains financial tables/statements
            'narrative' - Contains MD&A, outlook, risk discussion
            'both' - Contains both types
        """
        # Patterns indicating financial tables
        financial_patterns = [
            r'\b\d{1,3}(?:,\d{3})+(?:\.\d{2})?\b',  # Numbers with commas (e.g., 1,234,567.00)
            r'(?:total|net|gross)\s+(?:revenue|income|profit|assets|liabilities)',
            r'(?:statement of|งบ)',
        ]
        
        # Patterns indicating narrative content
        narrative_patterns = [
            r'(?:outlook|risk factors|management discussion|business overview)',
            r'(?:strategy|challenges|opportunities|headwinds)',
        ]
        
        has_financial = any(re.search(p, text, re.IGNORECASE) for p in financial_patterns)
        has_narrative = any(re.search(p, text, re.IGNORECASE) for p in narrative_patterns)
        
        if has_financial and has_narrative:
            return 'both'
        elif has_financial:
            return 'financial'
        elif has_narrative:
            return 'narrative'
        return 'other'

    def _infer_section(self, text: str) -> str:
        """Infer a human-readable section name for citations."""
        section_patterns = [
            (r"statement of financial position|งบแสดงฐานะการเงิน", "Statement of Financial Position"),
            (r"statement of comprehensive income|income statement|งบกำไรขาดทุน", "Statement of Comprehensive Income"),
            (r"cash flow|งบกระแสเงินสด", "Statement of Cash Flows"),
            (r"management discussion|md&a|management['’]s discussion", "Management Discussion and Analysis"),
            (r"risk factors|ความเสี่ยง", "Risk Factors"),
            (r"business overview|ลักษณะการประกอบธุรกิจ", "Business Overview"),
            (r"chairman|ceo|shareholders|message from", "Management Message"),
        ]

        for pattern, label in section_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                return label

        category = self._categorize_page(text)
        if category == "financial":
            return "Financial Statement"
        if category == "narrative":
            return "Narrative Disclosure"
        if category == "both":
            return "Mixed Financial and Narrative"
        return "Other"
    
    def extract_with_tables(self) -> List[Document]:
        """
        Extract text from PDF with table structure preserved using pdfplumber.
        
        Returns:
            List of Document objects with metadata including page number and category
        """
        documents = []
        
        with pdfplumber.open(self.pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages, 1):
                # Extract text
                text = page.extract_text() or ""
                
                # Skip pages without relevant keywords
                if not self._page_contains_keywords(text):
                    continue
                
                # Extract tables if present
                tables = page.extract_tables()
                table_text = ""
                
                if tables:
                    for table in tables:
                        if table:
                            # Convert table to markdown-like format for better LLM processing
                            table_text += self._table_to_markdown(table) + "\n\n"
                
                # Combine text and tables
                full_content = text
                if table_text:
                    full_content += "\n\n[EXTRACTED TABLES]\n" + table_text
                
                # Categorize the page
                category = self._categorize_page(full_content)
                
                doc = Document(
                    page_content=full_content,
                    metadata={
                        "source": str(self.pdf_path),
                        "page": page_num,
                        "category": category,
                        "section": self._infer_section(full_content),
                        "has_tables": len(tables) > 0
                    }
                )
                documents.append(doc)
        
        return documents
    
    def _table_to_markdown(self, table: List[List]) -> str:
        """Convert a table to markdown format."""
        if not table or not table[0]:
            return ""
        
        lines = []
        for i, row in enumerate(table):
            # Clean cells
            clean_row = [str(cell).strip() if cell else "" for cell in row]
            lines.append("| " + " | ".join(clean_row) + " |")
            
            # Add separator after header
            if i == 0:
                lines.append("|" + "|".join(["---"] * len(clean_row)) + "|")
        
        return "\n".join(lines)
    
    def load_and_split(self) -> Tuple[List[Document], List[Document]]:
        """
        Load PDF, filter relevant pages, split into chunks.
        
        Returns:
            Tuple of (financial_docs, narrative_docs) for separate indexing
        """
        documents = self.extract_with_tables()
        
        # Split documents into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        
        financial_docs = []
        narrative_docs = []
        
        for doc in documents:
            chunks = text_splitter.split_documents([doc])
            
            # Preserve category metadata in chunks
            for chunk in chunks:
                chunk.metadata["category"] = doc.metadata["category"]
                chunk.metadata["page"] = doc.metadata["page"]
                chunk.metadata["section"] = doc.metadata.get("section", "Unknown")
                
                if doc.metadata["category"] in ["financial", "both"]:
                    financial_docs.append(chunk)
                if doc.metadata["category"] in ["narrative", "both"]:
                    narrative_docs.append(chunk)
        
        return financial_docs, narrative_docs
    
    def get_summary(self) -> dict:
        """Get a summary of the loaded document."""
        documents = self.extract_with_tables()
        
        categories = {"financial": 0, "narrative": 0, "both": 0, "other": 0}
        for doc in documents:
            cat = doc.metadata.get("category", "other")
            categories[cat] = categories.get(cat, 0) + 1
        
        return {
            "total_relevant_pages": len(documents),
            "page_categories": categories,
            "source": str(self.pdf_path)
        }


def ingest_report(pdf_path: str) -> Tuple[List[Document], List[Document]]:
    """
    Main entry point for report ingestion.
    
    Args:
        pdf_path: Path to the 56-1 One Report PDF
        
    Returns:
        Tuple of (financial_documents, narrative_documents)
    """
    loader = SmartPDFLoader(pdf_path)
    return loader.load_and_split()


if __name__ == "__main__":
    # Test with a sample PDF
    import sys
    if len(sys.argv) > 1:
        pdf_path = sys.argv[1]
        loader = SmartPDFLoader(pdf_path)
        
        print("Document Summary:")
        print(loader.get_summary())
        
        financial_docs, narrative_docs = loader.load_and_split()
        print(f"\nFinancial chunks: {len(financial_docs)}")
        print(f"Narrative chunks: {len(narrative_docs)}")
