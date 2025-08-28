import os
import uuid
from dotenv import load_dotenv
from pinecone.pinecone import Pinecone
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

load_dotenv()

class PineConeHandler:
    def __init__(self , index_name : str):
        pc = Pinecone(api_key= os.getenv('PINECONE_API_KEY'))
        if not pc.has_index(index_name):
            pc.create_index_for_model(
                name=index_name,
                cloud="aws",
                region="us-east-1",
                embed={
                "model": "llama-text-embed-v2",
                "field_map": {"text": "chunk_text"}
                }
            )

        self.index = pc.Index(index_name)

    def generate_page_content(self , file_path:str):
        loader = PyPDFLoader(file_path)
        docs = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = text_splitter.split_documents(docs)
        return chunks


    def save_embeddings_user(self , user_info : str , heading :str):
        vector_id = str(uuid.uuid4())
        try :
            self.index.upsert_records(
                "note_space",
                records = [
                    {
                        "id" : vector_id ,
                        "text" : user_info ,
                        "heading" : heading
                    }
                ]
            )
            return "User Date is Uploaded"
        except Exception as e:  # Catching a general exception
            print(f"An unexpected error occurred: {e}")


    def save_embeddings_research(self, file_path :str  , title : str , name : str ):
        chunks  = self.generate_page_content(file_path)
        records = []
        for i , chunk in enumerate(chunks) :
            records.append(
                {
                    "id" : f"{name}#{i}" ,
                    "text" : chunk[i] ,
                    "title" : title
                }
            )

        try :
            self.index.upsert_records(
                "research_space",
                records = records
            )
            return "User Date is Uploaded"
        except Exception as e:  # Catching a general exception
            print(f"An unexpected error occurred: {e}")


    def compare_embeddings(self , user_prompt :str , is_research : bool) -> str:
        namespace = "research_space"
        if is_research is False :
            namespace = "note_space"
        filtered_results = self.index.search(
            namespace= namespace,
            query= {
                "top_k" : 3 ,
                "inputs": {"text": user_prompt}
            }
        )
        results_list = filtered_results['result']['hits']
        context = ""
        for results in results_list:
            context+=results['fields']['text']
        return context

