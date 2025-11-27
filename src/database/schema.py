from dataclasses import dataclass
from typing import List


@dataclass
class DocsSection:
    title: str
    content: str
    embedding: List[str]