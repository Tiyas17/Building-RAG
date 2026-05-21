from langchain_chroma import Chroma
from langchain_huggingface import ChatHuggingFace, HuggingFaceEmbeddings
from langchain_huggingface import HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()

persistent_dir="db/chroma_db"

embedding_model=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

db=Chroma(persist_directory=persistent_dir, embedding_function=embedding_model, collection_metadata={"hnsw:space": "cosine"})

query = "Tell me about AWS."

retreiver=db.as_retriever(search_kwargs={"k": 5})

relevant_docs=retreiver.invoke(query)

print(f"User query: {query}")
print("---Context---")
for i,doc in enumerate(relevant_docs,1):
    print(f"Document {i}:\n{doc.page_content}\n")


combined_input = f"""Based on the following documents, please answer this question: {query}

Documents:
{chr(10).join([f"- {doc.page_content}" for doc in relevant_docs])}

Please provide a clear, helpful answer using only the information from these documents. If you can't find the answer in the documents, say "I don't have enough information to answer that question based on the provided documents."
"""
llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",  # change model here
    task="conversational",
    max_new_tokens=256,
)
chat_model = ChatHuggingFace(llm=llm)
messages=[
    SystemMessage(content="You are a helpful assistant that answers questions based on provided documents."),
    HumanMessage(content=combined_input),]

result=chat_model.invoke(messages)
print("\n---Generated Answer---\n")
print("Content only:")
print(result.content)


# 1. What are Amazon's core business segments?
# 2. How much has Google invested in R&D over the last five years?
# 3. What is Microsoft Azure?
# 4. What is Amazon Bedrock?
# 5. What custom chips has Amazon developed for ML workloads?