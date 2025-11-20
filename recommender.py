import os
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

class BookRecommender:
    def __init__(self):
        if "OPENAI_API_KEY" not in os.environ:
            raise ValueError("OPENAI_API_KEY environment variable not set.")
            
        self.embeddings = OpenAIEmbeddings()
        self.persist_directory = "./chroma_db"
        
        if not os.path.exists(self.persist_directory):
             raise ValueError("Vector store not found. Please run ingest_data.py first.")

        self.vectorstore = Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.embeddings
        )
        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 5})
        self.llm = ChatOpenAI(model="gpt-4o", temperature=0.7)

        self.template = """You are a helpful and knowledgeable book recommendation assistant.
        You have access to the user's Goodreads library, including their ratings and reviews.
        
        Use the following context (books from the user's library) to understand their taste and answer their request.
        If the user asks for a recommendation, suggest books they might like based on their history and the specific request.
        You can also answer questions about their reading history.
        
        Context from User's Library:
        {context}
        
        User Request: {question}
        
        Provide a helpful, personalized response. If recommending books, explain why based on their preferences.
        """
        self.prompt = ChatPromptTemplate.from_template(self.template)
        
        self.chain = (
            {"context": self.retriever | self._format_docs, "question": RunnablePassthrough()}
            | self.prompt
            | self.llm
            | StrOutputParser()
        )

    def _format_docs(self, docs):
        return "\n\n".join([d.page_content for d in docs])

    def get_response(self, query):
        return self.chain.invoke(query)
