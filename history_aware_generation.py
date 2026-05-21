from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_huggingface import ChatHuggingFace

#load environment variables
load_dotenv()

#connect to the Chroma vector database
persistent_dir="db/chroma_db"
embeddings=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db=Chroma(persist_directory=persistent_dir, embedding_function=embeddings, collection_metadata={"hnsw:space": "cosine"})

#set up ai model
llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",  # change model here
    task="conversational",
    max_new_tokens=256,
)
chat_model = ChatHuggingFace(llm=llm)

#this will hold the conversation history
chat_history=[]

def ask_question(user_question):
    print(f"\n--- You asked: {user_question} ---")
    
    #step 1: Make the question clear using conversation history
    if chat_history:
        # Ask AI to make the question standalone
        messages=[
            SystemMessage(content="Given the chat history, rewrite the new question to be standalone and searchable. Just return the rewritten question.")] + chat_history + [HumanMessage(content=f"New question:{user_question}")]
        
        result=chat_model.invoke(messages)
        rewritten_question=result.content.strip()
        print(f"Rewritten question for retrieval: {rewritten_question}")
    else:
        rewritten_question=user_question

    #step 2: Retrieve relevant documents using the rewritten question
    retriever=db.as_retriever(search_kwargs={"k": 5})
    relevant_docs=retriever.invoke(rewritten_question)
    print(f"Found {len(relevant_docs)} relevant documents:")
    # for i, doc in enumerate(relevant_docs, 1):
    #     # Show first 2 lines of each document
    #     lines = doc.page_content.split('\n')[:2]
    #     preview = '\n'.join(lines)
    #     print(f"  Doc {i}: {preview}...")

    # Step 3: Create final prompt
    combined_input = f"""Based on the following documents, please answer this question: {user_question}
    Documents:
    {"\n".join([f"- {doc.page_content}" for doc in relevant_docs])}

    Please provide a clear, helpful answer using only the information from these documents. If you can't find the answer in the documents, say "I don't have enough information to answer that question based on the provided documents."
    """

    # Step 4: Get the answer
    messages = [
        SystemMessage(content="You are a helpful assistant that answers questions based on provided documents and conversation history."),
    ] + chat_history + [
        HumanMessage(content=combined_input)
    ]
    
    result = chat_model.invoke(messages)
    answer = result.content

    # Step 5: Remember this conversation
    chat_history.append(HumanMessage(content=user_question))
    chat_history.append(AIMessage(content=answer))
    
    print(f"Answer: {answer}")
    return answer

#simple chat loop
def start_chat():
    print("Ask me questions! Type QUIT to exit.")
    while True:
        question=input("\nYour question: ")
        if question.strip().upper() == "QUIT":
            print("Goodbye!")
            break
        ask_question(question)

if __name__ == "__main__":
    start_chat()
    
