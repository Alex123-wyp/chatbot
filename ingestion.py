import asyncio
import logging
import os
import ssl
from typing import List
import certifi
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_tavily import TavilyCrawl


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


load_dotenv()

# Configure SSL context to use certifi certificates
ssl_context = ssl.create_default_context(cafile=certifi.where())
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small", show_progress_bar=False, chunk_size=50, max_retries=10)

# Initialization Vector Store
vectorstore = PineconeVectorStore(index_name="langchain-doc-2026", embedding=embeddings)

crawler = TavilyCrawl(
    max_depth=2,
    max_breadth=5,
    limit=20,
    extract_depth="advanced",
    include_images=False,
)


def crawl_results_to_documents(crawl_result: dict) -> list[Document]:
    """Convert Tavily crawl results into LangChain Document objects."""
    documents = []

    for item in crawl_result.get("results", []):
        raw_content = item.get("raw_content")
        if not raw_content:
            continue

        documents.append(
            Document(
                page_content=raw_content,
                metadata={
                    "source": item.get("url"),
                    "images": item.get("images", []),
                },
            )
        )
    return documents


async def main():
    """Main async function to orchestrate the entire process"""
    result = crawler.invoke({
        "url": "https://python.langchain.com/",
        "instructions": "content on ai agents"
    })
    documents = crawl_results_to_documents(result)
    print(f"Created {len(documents)} documents")

    if documents:
        # Print 500 letters in the first Document element
        print(documents[0].page_content[:500])
        print(documents[0].metadata)

        # Split document into chunks
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=4000, chunk_overlap=200)
        splitted_docs = text_splitter.split_documents(documents)

async def index_documents_async(documents: List[Document], batch_size: int = 50):
    # Create batches
    batches = [
        documents[i : i + batch_size] for i in range(0, len(documents), batch_size)
    ]


async def add_batch(batch: List[Document]):
    try:
        await vectorstore.aadd_documents(batch)
    except Exception as e:
        return False
    return True


if __name__ == "__main__":
    asyncio.run(main())
