from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
load_dotenv()

persistent_dir = "db/chroma_db"

embedding_model=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

db=Chroma(persist_directory=persistent_dir, embedding_function=embedding_model, collection_metadata={"hnsw:space": "cosine"})

query="Summarize the primary drivers behind the increasing capital expenditures and global data center expansions for these companies"

retriever=db.as_retriever(search_type="mmr",search_kwargs={"k": 5})

# retriever=db.as_retriever(
#     search_type="similarity_score_threshold",
#     search_kwargs={
#         "k": 3,
#         "score_threshold": 0.3
#     }
# )

relevant_docs=retriever.invoke(query)
print(f"User query: {query}")
#Display results
for i,doc in enumerate(relevant_docs,1):
    print(f"Document {i}:\n{doc.page_content}\n")
