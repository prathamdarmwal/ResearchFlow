import os

from click import prompt
from dotenv import load_dotenv
from langchain_community.document_loaders import ArxivLoader
from langchain_community.tools import TavilySearchResults
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.constants import START, END
from langgraph.graph import StateGraph
from PineConeHandler import PineConeHandler
from State import State




class GraphFlow:
    def __init__(self , pinecone_handler : PineConeHandler):
        load_dotenv()
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash",
            api_key=os.getenv("GEMINI_API_KEY")
        )
        self.graph = self.build_graph()
        self.pinecone_handler = pinecone_handler

    def build_graph(self):
        flow = StateGraph(State)
        flow = self.add_nodes(flow)
        flow = self.add_edges(flow)
        return flow.compile()

    def add_nodes(self , flow):

        flow.add_node("answer_path", self.answer_path)

        flow.add_node("topic_generation", self.topic_generation)

        flow.add_node("search_arxiv", self.search_arxiv)

        flow.add_node("search_research_paper", self.search_research_paper)

        flow.add_node("search_user_notes", self.search_user_notes)

        flow.add_node("verify_context", self.verify_context)

        flow.add_node("verify_context_user", self.verify_context_user)

        flow.add_node("generate_response", self.generate_response)

        flow.add_node("search_internet", self.search_internet)

        return flow

    def add_edges(self , flow):
        # Entry point → first classification
        flow.add_edge(START, "answer_path")

        # Classification decision
        flow.add_conditional_edges("answer_path" , self.route_answer_path)

        # If topic generation → search arxiv
        flow.add_edge("topic_generation", "search_arxiv")
        flow.add_edge("search_arxiv", END)

        # If research paper search → verify context
        flow.add_edge("search_research_paper", "verify_context")

        # Verify context decisions
        flow.add_conditional_edges("verify_context", self.route_verify_context_path)

        # User notes search → verify again
        flow.add_edge("search_user_notes", "verify_context_user")

        # Verify user context again
        flow.add_conditional_edges("verify_context_user", self.route_verify_context_user_path)

        # Internet search → final response
        flow.add_edge("search_internet", END)

        # Any final response → END
        flow.add_edge("generate_response", END)
        return flow

    def answer_path(self , state : State) -> str:
        prompt = ChatPromptTemplate.from_template(
            "Based on the user query classify it on the basis of wether it is trying to ask a question from research paper or search  about research papers of different topics"
            "Query : {query}"
            "Return the response as 1 or 0  , 1 for question asking ,  0 for research paper searching"
        )
        chain = prompt | self.llm
        response = chain.invoke({"query" : state.query}).content
        print(response)
        return {"response" : response}

    def route_answer_path(self , state : State) -> str:
        response = state.response
        if response == 1 :
            return "topic_generation"
        else :
            return "search_research_paper"

    def topic_generation(self , state : State) -> State:
        prompt = ChatPromptTemplate.from_template(
            "Based on the query filter out and return the topic mentioned in the user query"
        )
        chain = prompt | self.llm
        response = chain.invoke({"query": state.query}).content
        print(response)
        return {"topic" : response}

    def search_arxiv(self , state : State ) -> State:
        loader = ArxivLoader(query=state.topic, load_max_docs=3)
        docs = loader.load()  # List[Document], has both content & metadata

        # Return updated state (LangGraph merges these into the main state)
        return {"papers": docs}

    def search_research_paper(self , state : State) -> State :
        context = self.pinecone_handler.compare_embeddings(user_prompt= state.query , is_research=True)
        return {"context" : context}

    def search_user_notes(self , state : State)-> State:
        context = self.pinecone_handler.compare_embeddings(user_prompt=state.query , is_research=False)
        return {"context" : state.context + context}


    def verify_context_user(self , state : State)->str:
        prompt = ChatPromptTemplate.from_template(
            "You are an AI that verifies whether the given context is sufficient to answer the user query.\n\n"
            "User Query:\n{query}\n\n"
            "Context:\n{context}\n\n"
            "If the context contains enough relevant information to answer the query, respond with 1.\n"
            "If it is insufficient or missing key details, respond with 0.\n"
            "Respond with only a single digit (1 or 0) and nothing else."
        )
        chain = prompt | self.llm
        response = chain.invoke({
            "query": state.query,
            "context": state.context
        }).content.strip()

        print(f"Verification Response: {response}")
        return {"response": response}


    def route_verify_context_user_path(self, state: State) -> str:
        response = state.response
        if response == "1":
            return "generate_response"
        else:
            return "search_internet"

    def verify_context(self, state: State) -> str:
        prompt = ChatPromptTemplate.from_template(
            "You are an AI that verifies whether the given context is sufficient to answer the user query.\n\n"
            "User Query:\n{query}\n\n"
            "Context:\n{context}\n\n"
            "If the context contains enough relevant information to answer the query, respond with 1.\n"
            "If it is insufficient or missing key details, respond with 0.\n"
            "Respond with only a single digit (1 or 0) and nothing else."
        )
        chain = prompt | self.llm
        response = chain.invoke({
            "query": state.query,
            "context": state.context
        }).content.strip()

        print(f"Verification Response: {response}")
        return {"response":response}

    def route_verify_context_path(self, state: State) -> str:
        response = state.response
        if response == "1":
            return "generate_response"
        else:
            return "search_user_notes"


    def generate_response(self , state : State)->State :
        prompt = ChatPromptTemplate.from_template("""
                Based on the following search results, provide the best, most accurate, and concise answer.

                Query: {query}

                Context:
                {context}

                Best Answer:
                """)
        chain = prompt | self.llm
        response = chain.invoke({"query": state.query, "context": state.context}).content
        return {"response": response}

    def search_internet(self , state : State)-> State:
        TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
        if not TAVILY_API_KEY:
            raise ValueError("TAVILY_API_KEY not found. Please set it in the .env file or environment variables.")
        search_tool = TavilySearchResults(max_results=5, tavily_api_key=TAVILY_API_KEY)
        results = search_tool.invoke(state.query)

        search_context = "\n\n".join(
            [f"Title: {r['title']}\nURL: {r['url']}\nContent: {r['content']}" for r in results]
        )

        prompt = ChatPromptTemplate.from_template("""
        Based on the following search results, provide the best, most accurate, and concise answer.

        Query: {query}

        Search Results:
        {search_context}

        Best Answer:
        """)
        chain = prompt | self.llm
        response = chain.invoke({"query": state.query , "search_context" : search_context}).content
        print(response)
        return {"response" : response}


    def run(self, text):
        return self.graph.invoke({"query": text , "topic" : "" , "context" : "" , "response" : "" , "papers" : []})