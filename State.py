from pydantic import BaseModel



class State(BaseModel):
    query : str
    context : str
    topic : str
    papers : list
    response : str

