"""
Seed the NEXUS database with public filings.

The repo's ingestion/orchestrator.py cannot run as committed (it imports names
that do not exist: PDFParser, TextChunker, extract_financial_metrics) and its
storage helpers pass string ids into SERIAL columns. This script uses the same
building blocks that do work - LayoutAwareParser, chunk_document, embed_texts -
and writes rows the schema actually accepts.

Usage:
    python ingest_demo.py data/pdfs/berkshire-2024.pdf "Berkshire Hathaway" 2024 "Annual Report"
"""

import asyncio
import sys

from loguru import logger

import fitz  # PyMuPDF: fast, low-memory text extraction

from ingestion.parser import ParsedDocument, ParsedSection
from ingestion.chunker import chunk_document
from ingestion.embedder import embed_texts
from db.neon import fetchrow, execute


def _vec(embedding) -> str:
    return "[" + ",".join(str(float(x)) for x in embedding) + "]"


def parse_pdf(pdf_path: str, company: str, year: int, doc_type: str, max_pages: int = 0) -> ParsedDocument:
    """Page-level text extraction with pdfplumber.

    LayoutAwareParser is left untouched but cannot run here: its heading pass
    needs pymupdf4llm, whose current releases either fail to install on this
    Python or crash against current PyMuPDF. Page-level sections keep page
    numbers, which is what the citations need.
    """
    doc_id = f"{company.lower().replace(' ', '_')}_{doc_type.lower().replace(' ', '_')}_{year}"
    sections = []
    with fitz.open(pdf_path) as pdf:
        for i, page in enumerate(pdf, start=1):
            if max_pages and i > max_pages:
                break
            text = (page.get_text() or "").strip()
            if len(text) < 200:
                continue
            sections.append(
                ParsedSection(
                    section_id=f"{doc_id}_p{i}",
                    doc_id=doc_id,
                    heading=f"Page {i}",
                    heading_level=1,
                    sequence_order=i,
                    content_type="text",
                    raw_text=text,
                    page_number=i,
                )
            )
        page_count = len(pdf)
    return ParsedDocument(
        doc_id=doc_id,
        company=company,
        year=year,
        doc_type=doc_type,
        filename=pdf_path.split("/")[-1],
        page_count=page_count,
        sections=sections,
    )


async def ingest(pdf_path: str, company: str, year: int, doc_type: str = "Annual Report") -> dict:
    parsed = parse_pdf(pdf_path, company, year, doc_type)
    logger.info(f"parsed {len(parsed.sections)} pages of {parsed.page_count}")

    chunks = chunk_document(parsed)
    logger.info(f"chunked into {len(chunks)} chunks")

    embeddings = await asyncio.to_thread(embed_texts, [c.text for c in chunks], show_progress=False)
    logger.info(f"embedded {len(embeddings)} chunks")

    doc_row = await fetchrow(
        """INSERT INTO documents (company, year, doc_type, filename, page_count, stage_completed)
           VALUES ($1,$2,$3,$4,$5,'embedded') RETURNING doc_id""",
        company, year, doc_type, parsed.filename, parsed.page_count,
    )
    doc_id = doc_row["doc_id"]

    section_map = {}
    for section in parsed.sections:
        row = await fetchrow(
            """INSERT INTO sections (doc_id, heading, heading_level, sequence_order, content_type, raw_text, token_count)
               VALUES ($1,$2,$3,$4,$5,$6,$7) RETURNING section_id""",
            doc_id, (section.heading or "")[:500], section.heading_level, section.sequence_order,
            section.content_type, section.raw_text, section.token_count,
        )
        section_map[section.section_id] = row["section_id"]

    chunk_map = {}
    for chunk, embedding in zip(chunks, embeddings):
        row = await fetchrow(
            """INSERT INTO chunks (doc_id, section_id, chunk_level, text, token_count, embedding, page_number)
               VALUES ($1,$2,$3,$4,$5,$6::vector,$7) RETURNING chunk_id""",
            doc_id, section_map.get(chunk.section_id), chunk.chunk_level, chunk.text,
            chunk.token_count, _vec(embedding), chunk.page_number,
        )
        chunk_map[chunk.chunk_id] = row["chunk_id"]

    for chunk in chunks:
        parent = chunk_map.get(chunk.parent_chunk_id) if chunk.parent_chunk_id else None
        if parent:
            await execute(
                "UPDATE chunks SET parent_chunk_id = $1 WHERE chunk_id = $2",
                parent, chunk_map[chunk.chunk_id],
            )

    return {
        "doc_id": doc_id,
        "company": company,
        "year": year,
        "sections": len(parsed.sections),
        "chunks": len(chunks),
    }


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print(__doc__)
        raise SystemExit(1)
    result = asyncio.run(ingest(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else "Annual Report"))
    print(result)
