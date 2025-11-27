import asyncio
import logging
import os
from dataclasses import dataclass

import asyncpg
import numpy as np
import torch
from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic_ai import Agent, RunContext
from sentence_transformers import SentenceTransformer

from src.database.db import database_connect

logger = logging.getLogger(__name__)

load_dotenv()

@dataclass
class Deps:
    openai: AsyncOpenAI
    pool: asyncpg.pool.Pool
    embedding_model: SentenceTransformer

prompt = ("Du beantwortest Fragen zum Building und Facility Management und greifst dafür auf Dokumente in der Datenbank zu."
          "Antworte nur mit dem, was du in der Datenbank findest und erfinde nichts dazu!")

agent = Agent('openai:gpt-5-mini', deps_type=Deps, system_prompt=prompt)


@agent.tool
async def retrieve(context: RunContext[Deps], search_query: str) -> str:
    """Retrieve documentation sections from a database based on a search query.
    Args:
        context: The call context.
        search_query: The search query.
    """
    logger.info(f"Create embedding for {search_query}")
    with torch.no_grad():
        sq_embedding = embedding_model.encode(search_query).tolist()
        embedding_array = np.array(sq_embedding, dtype=np.float32)
        vector_str = '[' + ','.join(f'{x:.6f}' for x in embedding_array) + ']'

    rows = await context.deps.pool.fetch(
        'SELECT id, title, content FROM doc_sections ORDER BY embedding <-> $1 LIMIT 1',
        vector_str,
    )
    return '\n\n'.join(
        f'# Document name: {row["title"]}\n\n{row["content"]}\n'
        for row in rows
    )


async def run_agent(query: str):
    """Entry point to run the agent and perform RAG based question answering."""
    openai = AsyncOpenAI()

    async with database_connect(True) as pool:
        deps = Deps(openai=openai, pool=pool, embedding_model=embedding_model)
        answer = await agent.run(query, deps=deps)
    print(answer.output)

if __name__ == '__main__':
    model_name = os.getenv("EMBEDDING_MODEL")
    embedding_model = SentenceTransformer(model_name)
    asyncio.run(run_agent("Was zeigt die Brandmeldeanlage an, wenn ein Brandfall besteht?"))


    # Woraus bestehen die VELUX Fenster
    # Wo ist der Firmensitz des Fensterherstellers VELUX
    # Was zeigt die Brandmeldeanlage an, wenn eine Störung besteht?