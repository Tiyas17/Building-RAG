import os
#to read the source like pdf,ppt,doc,txt files
from langchain_community.document_loaders import TextLoader, DirectoryLoader
#for splitting the text into smaller chunks
from langchain_text_splitters import CharacterTextSplitter
#to create vector embeddings from the text chunks
from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
#to store the vector embeddings in a vector database
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

#1. Load the source documents
#2. Chunking the files
#3. Embeddings and storing in vector database


import os

from langchain_community.document_loaders import DirectoryLoader, TextLoader


def load_documents(docs_path="docs"):
    """
    Load all .txt files from the docs directory.
    """

    print(f"Loading documents from {docs_path}...")

    if not os.path.exists(docs_path):
        raise FileNotFoundError(
            f"The directory {docs_path} does not exist. "
            "Please create it and add your documents."
        )

    loader = DirectoryLoader(
        path=docs_path,
        glob="*.txt",
        loader_cls=TextLoader,
    )

    documents = loader.load()

    if len(documents) == 0:
        raise FileNotFoundError(
            f"No .txt files found in {docs_path}. "
            "Please add your documents."
        )

    for i, doc in enumerate(documents[:2]):
        print(f"\nDocument {i + 1}:")
        print(f"Source: {doc.metadata.get('source')}")
        print(f"Content length: {len(doc.page_content)} characters")
        print(f"Content preview: {doc.page_content[:100]}...")
        print(f"Metadata: {doc.metadata}")

    return documents


def split_documents(documents,
                    chunk_size=1000,
                    chunk_overlap=150):
    """
    Split documents into smaller chunks.
    """

    print("\nChunking documents...")

    text_splitter = CharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunks = text_splitter.split_documents(documents)

    print(f"Created {len(chunks)} chunks.")

    if chunks:
        for i, chunk in enumerate(chunks[:3]):
            print(f"\nChunk {i + 1}")
            print(f"Chunk length: {len(chunk.page_content)}")
            print(f"Preview: {chunk.page_content[:150]}...")
            print(f"Metadata: {chunk.metadata}")

        if len(chunks) > 3:
            print(f"\n...and {len(chunks) - 3} more chunks.")

    return chunks

def create_vector_store(chunks, persist_directory="db/chroma_db"):
    """
    Create embeddings locally and store in ChromaDB.
    No OpenAI credits needed.
    """

    print("\nCreating local embeddings...")

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    print("Storing embeddings in ChromaDB...")

    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"}
    )

    print(f"Vector DB stored successfully at: {persist_directory}")
    print(f"Total chunks stored: {len(chunks)}")

    return vector_db

def main():
    print("Main function started")
    documents= load_documents(docs_path="docs")
    chunks=split_documents(documents)
    vector_db=create_vector_store(chunks)
    print("Main function completed")


if __name__ == "__main__":
    main()