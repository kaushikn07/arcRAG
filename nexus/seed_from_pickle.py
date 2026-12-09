"""Resumable seeding: insert a parsed document from a pickle, one batch at a time.

Usage: python seed_from_pickle.py /tmp/bh2024.pkl /tmp/state-bh2024.json [batch]
Re-run until it prints DONE; each run is safe to interrupt.
"""

import asyncio
import json
import os
import sys

from loguru import logger

from ingestion.embedder import embed_texts
from db.neon import fetchrow, execute


def _vec(embedding) -> str:
    return "[" + ",".join(str(float(x)) for x in embedding) + "]"


async def main(pickle_path: str, state_path: str, batch: int = 120) -> None:
    import pickle

    data = pickle.load(open(pickle_path, "rb"))
    parsed, chunks = data["parsed"], data["chunks"]

    state = {"doc_id": None, "sections": {}, "chunks": {}}
    if os.path.exists(state_path):
        state = json.load(open(state_path))

    if state["doc_id"] is None:
        row = await fetchrow(
            """INSERT INTO documents (company, year, doc_type, filename, page_count, stage_completed)
               VALUES ($1,$2,$3,$4,$5,'embedded') RETURNING doc_id""",
            parsed.company, parsed.year, parsed.doc_type, parsed.filename, parsed.page_count,
        )
        state["doc_id"] = row["doc_id"]
        for section in parsed.sections:
            srow = await fetchrow(
                """INSERT INTO sections (doc_id, heading, heading_level, sequence_order, content_type, raw_text, token_count)
                   VALUES ($1,$2,$3,$4,$5,$6,$7) RETURNING section_id""",
                state["doc_id"], (section.heading or "")[:500], section.heading_level,
                section.sequence_order, section.content_type, section.raw_text,
                getattr(section, "token_count", 0) or 0,
            )
            state["sections"][section.section_id] = srow["section_id"]
        json.dump(state, open(state_path, "w"))
        logger.info(f"document {state['doc_id']} with {len(state['sections'])} sections")

    pending = [c for c in chunks if c.chunk_id not in state["chunks"]][:batch]
    if not pending:
        for chunk in chunks:
            parent = state["chunks"].get(chunk.parent_chunk_id) if chunk.parent_chunk_id else None
            if parent:
                await execute(
                    "UPDATE chunks SET parent_chunk_id=$1 WHERE chunk_id=$2 AND parent_chunk_id IS NULL",
                    parent, state["chunks"][chunk.chunk_id],
                )
        print(f"DONE {len(state['chunks'])}/{len(chunks)} chunks")
        return

    embeddings = embed_texts([c.text for c in pending], show_progress=False)
    for chunk, embedding in zip(pending, embeddings):
        row = await fetchrow(
            """INSERT INTO chunks (doc_id, section_id, chunk_level, text, token_count, embedding, page_number)
               VALUES ($1,$2,$3,$4,$5,$6::vector,$7) RETURNING chunk_id""",
            state["doc_id"], state["sections"].get(chunk.section_id), chunk.chunk_level,
            chunk.text, chunk.token_count, _vec(embedding), chunk.page_number,
        )
        state["chunks"][chunk.chunk_id] = row["chunk_id"]
    json.dump(state, open(state_path, "w"))
    print(f"PROGRESS {len(state['chunks'])}/{len(chunks)}")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 120))
