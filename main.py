import os
import shutil
from typing import List
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Import your graph and utility functions
from graph import anti_gravity_app
from utils import ingest_documents

app = FastAPI(title="Adaptive RAG API")

# Configure CORS so the React frontend can communicate with the backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust this in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request model for the chat endpoint
class ChatRequest(BaseModel):
    question: str

@app.post("/api/chat")
async def chat_endpoint(request: ChatRequest):
    """
    Receives a question from the user, runs the Adaptive RAG pipeline,
    and returns the final generated answer.
    """
    if not request.question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    inputs = {"question": request.question, "loop_count": 0}
    final_generation = None
    
    try:
        # Stream through the graph nodes until the end
        for output in anti_gravity_app.stream(inputs):
            for key, value in output.items():
                print(f"Finished node: '{key}'")
                if "generation" in value:
                    final_generation = value["generation"]
        
        if final_generation:
            return {"answer": final_generation}
        else:
            return {"answer": "I'm sorry, I couldn't generate an answer based on the current context."}
            
    except Exception as e:
        print(f"Error during generation: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/upload")
async def upload_endpoint(files: List[UploadFile] = File(...)):
    """
    Receives files from the user, saves them to an uploads directory,
    and ingests them into the Chroma vectorstore.
    """
    upload_dir = "./uploads"
    os.makedirs(upload_dir, exist_ok=True)
    
    saved_files = []
    
    try:
        # Save all uploaded files to disk
        for file in files:
            file_path = os.path.join(upload_dir, file.filename)
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            saved_files.append(file.filename)
        
        # Ingest the documents into the vectorstore
        ingest_documents(upload_dir)
        
        return {"message": "Files successfully uploaded and ingested.", "files": saved_files}
        
    except Exception as e:
        print(f"Error during upload/ingestion: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    # Run the server on port 8080
    uvicorn.run(app, host="0.0.0.0", port=8080)
