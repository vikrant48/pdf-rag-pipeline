import re
import logging
from collections import defaultdict
from typing import List, Dict, Set
from langchain_core.documents import Document

# Configure logging
logger = logging.getLogger(__name__)

# Regular expressions for standalone page numbers
PAGE_NUMBER_PATTERNS = [
    re.compile(r'^\s*\d+\s*$'),                                      # e.g., "12" or " 12 "
    re.compile(r'^\s*page\s+\d+\s*$', re.IGNORECASE),                # e.g., "Page 12"
    re.compile(r'^\s*-\s*\d+\s*-\s*$'),                             # e.g., "- 12 -"
    re.compile(r'^\s*\[\s*\d+\s*\]\s*$'),                           # e.g., "[12]"
    re.compile(r'^\s*\b(?:page|pg)\b\.?\s*\d+\s*of\s*\d+\s*$', re.IGNORECASE), # e.g., "Page 1 of 10"
]

# Headers, footers and page numbers only appear in the first/last few lines of a page
EDGE_LINES = 3

def is_page_number_line(stripped_line: str) -> bool:
    """Helper to detect if a line is a standalone page number."""
    return any(pattern.match(stripped_line) for pattern in PAGE_NUMBER_PATTERNS)

def is_table_line(stripped_line: str) -> bool:
    """Markdown table rows produced by ingest.py must never be stripped."""
    return stripped_line.startswith("|")

def edge_line_indices(lines: List[str], edge: int = EDGE_LINES) -> Set[int]:
    """Indices of the first and last `edge` non-empty lines of a page."""
    non_empty = [i for i, line in enumerate(lines) if line.strip()]
    return set(non_empty[:edge]) | set(non_empty[-edge:])

def detect_headers_footers(docs: List[Document], threshold: float = 0.6) -> Set[str]:
    """
    Identifies lines that appear at the top or bottom edge of more than
    threshold (60%) of the document pages. Only runs if there are 3 or more pages.
    Lines in the body of a page and markdown table rows are never candidates.
    """
    total_pages = len(docs)
    if total_pages < 3:
        return set()

    line_page_counts = defaultdict(int)

    for doc in docs:
        # Normalize newlines and collect unique edge lines on each page
        lines = doc.page_content.replace("\r\n", "\n").splitlines()
        unique_lines_on_page = set()

        for idx in edge_line_indices(lines):
            stripped = lines[idx].strip()
            if stripped and not is_table_line(stripped):
                unique_lines_on_page.add(stripped)

        for line in unique_lines_on_page:
            line_page_counts[line] += 1

    recurring_lines = set()
    for line, count in line_page_counts.items():
        if (count / total_pages) > threshold:
            recurring_lines.add(line)
            
    return recurring_lines

def clean_page_content(
    content: str, 
    header_footer_denylist: Set[str]
) -> str:
    """
    Cleans the raw text content of a single page:
    - Normalizes newlines
    - Strips header/footer and page number lines (only at the page's top/bottom edge)
    - Rejoins hyphenated line-break words (e.g. multi-\npage -> multipage)
    - Collapses excess vertical and horizontal whitespace
    """
    # 1. Normalize line endings
    content = content.replace("\r\n", "\n")
    lines = content.splitlines()
    edge = edge_line_indices(lines)

    # 2. Filter out repeating headers, footers, and page numbers at the page edges
    cleaned_lines = []
    for idx, line in enumerate(lines):
        stripped = line.strip()

        # Keep empty lines for now (we will collapse newlines later)
        if not stripped:
            cleaned_lines.append("")
            continue

        if idx in edge and not is_table_line(stripped):
            if stripped in header_footer_denylist:
                continue
            if is_page_number_line(stripped):
                continue

        cleaned_lines.append(line)

    text = "\n".join(cleaned_lines)

    # 3. Rejoin words hyphenated across a single line break when the next line
    # continues in lowercase: "multi-\npage" -> "multipage" ("COVID-\n19" is kept)
    text = re.sub(r'([A-Za-z])-[ \t]*\n[ \t]*([a-z])', r'\1\2', text)
    
    # 4. Collapse excess horizontal spacing (multiple spaces/tabs to a single space)
    text = re.sub(r'[ \t]+', ' ', text)
    
    # 5. Collapse excess vertical spacing (3+ newlines to 2 newlines)
    text = re.sub(r'\n{3,}', '\n\n', text)
    
    # Final trim of surrounding whitespace
    return text.strip()

def clean_documents(documents: List[Document]) -> List[Document]:
    """
    Takes a list of raw page-level Documents, normalizes the text in place,
    and returns the same list of Document objects with cleaned page_content.
    """
    # Group documents by doc_id (using project source path as fallback)
    grouped_docs = defaultdict(list)
    for doc in documents:
        doc_key = doc.metadata.get("doc_id") or doc.metadata.get("source", "default_doc")
        grouped_docs[doc_key].append(doc)
        
    for doc_id, doc_list in grouped_docs.items():
        logger.info(f"Cleaning document group '{doc_id}' with {len(doc_list)} pages")
        
        # Detect repeated headers/footers for this document group
        header_footer_denylist = detect_headers_footers(doc_list, threshold=0.6)
        if header_footer_denylist:
            logger.info(f"Detected {len(header_footer_denylist)} repeating headers/footers for '{doc_id}'")
            
        # Clean each page's content
        for doc in doc_list:
            doc.page_content = clean_page_content(doc.page_content, header_footer_denylist)
            
    return documents
