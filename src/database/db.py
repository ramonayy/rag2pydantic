import asyncio
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, AsyncGenerator

import asyncpg
import numpy as np
import torch
from anyio import create_task_group
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.transforms.chunker import HybridChunker
from dotenv import load_dotenv
from pydantic import TypeAdapter
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

from database.schema import DocsSection

logger = logging.getLogger(__name__)

logging.basicConfig(level=logging.DEBUG)

load_dotenv()

def list_pdf_paths(directory: str):
    pdf_paths = []
    for root, _, files in os.walk(directory):
        for file in files:
            if file.lower().endswith(".pdf"):
                pdf_paths.append(os.path.join(root, file))
    logger.info(f"PDFS: {pdf_paths}")
    return pdf_paths

async def build_search_db(pdf_paths: List[str]):
    """Build the search database."""
    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_ocr = False
    pipeline_options.generate_page_images = False
    pipeline_options.generate_picture_images = False

    docling_converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )
    model_name = os.getenv("EMBEDDING_MODEL")
    embedding_model = SentenceTransformer(model_name)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    chunker = HybridChunker(tokenizer=tokenizer)
    items = []
    for path in pdf_paths:
        doc_path = Path(path)
        docling_document = docling_converter.convert(doc_path).document
        docling_sections = chunker.chunk(docling_document)
        for section in docling_sections:
            with torch.no_grad():
                embedding = embedding_model.encode(section.text).tolist()
            item = DocsSection(
                title=path,
                content=section.text,
                embedding=embedding,
            )
            items.append(item)

    async with database_connect(True) as pool:
        logger.info("Creating database")
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(DB_SCHEMA)
                logger.debug("Database created")

        sem = asyncio.Semaphore(10)
        async with create_task_group() as tg:
            for item in items:
                logger.debug(f"Inserting {item}")
                tg.start_soon(insert_doc_section, sem, pool, item)

async def insert_doc_section(
    sem: asyncio.Semaphore,
    pool: asyncpg.Pool,
    item: DocsSection,
) -> None:
    async with sem:
        exists = await pool.fetchval('SELECT 1 FROM doc_sections WHERE title = $1', item.title)
        if exists:
            logger.info(f"Skipping document with path {item.title}")
            return
        logger.info(f"Inserting document {item.title}")
        embedding_array = np.array(item.embedding, dtype=np.float32)
        vector_str = '[' + ','.join(f'{x:.6f}' for x in embedding_array) + ']'
        await pool.execute(
            'INSERT INTO doc_sections (title, content, embedding) VALUES ($1, $2, $3)',
            item.title,
            item.content,
            vector_str,
        )

sections_ta = TypeAdapter(list[DocsSection])

# pyright: reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false
@asynccontextmanager
async def database_connect(
    create_db: bool = False,
) -> AsyncGenerator[asyncpg.Pool, None]:
    server_dsn = 'postgresql://rag_user:postgresiseasy@localhost:5433/db2rag'
    database = 'db2rag'
    if create_db:
        conn = await asyncpg.connect(server_dsn)
        try:
            db_exists = await conn.fetchval(
                'SELECT 1 FROM pg_database WHERE datname = $1', database
            )
            if not db_exists:
                await conn.execute(f'CREATE DATABASE {database}')
        finally:
            await conn.close()

    pool = await asyncpg.create_pool(f'{server_dsn}')
    try:
        yield pool
    finally:
        await pool.close()


DB_SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS doc_sections (
    id serial PRIMARY KEY,
    title text NOT NULL,
    content text NOT NULL,
    -- text-embedding-3-small returns a vector of 1536 floats
    embedding vector(1024) NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_doc_sections_embedding ON doc_sections USING hnsw (embedding vector_l2_ops);
"""

if __name__ == '__main__':
    pfd_paths = list_pdf_paths(r"C:\Users\ma1021716\PycharmProjects\rag2pydantic\data")
    asyncio.run(build_search_db(pfd_paths))