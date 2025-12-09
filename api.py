from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_chroma import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
import shutil, os
from transformers import pipeline
from index_markdown_to_chroma import load_document

# Load RAG components
embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma(persist_directory="./chroma_index", embedding_function=embedding)
retriever = vectorstore.as_retriever(search_kwargs={"k": 1})

# Load TinyLlama or another small HF model
qa_pipeline = pipeline("text-generation", model="TinyLlama/TinyLlama-1.1B-Chat-v1.0", tokenizer="TinyLlama/TinyLlama-1.1B-Chat-v1.0")

app = FastAPI(
  title="WADComsAI API",
  description="Awesome WADComsAI API",
  version="1.0.0"
)
# bot = Chatbot()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Or specify your frontend URL, e.g., ["http://localhost:3000"]
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class Query(BaseModel):
    question: str

NOTES_DIR = "./notes_md/_wadcoms"
TRAIN_SCRIPT = "train_lora.py"

@app.post("/ask")
def ask_bot(query: Query):
    docs = retriever.invoke(query.question)
    context = "\n".join([doc.page_content for doc in docs])

    prompt = f"""You are a cybersecurity assistant trained on internal Markdown documentation.
Your job is to answer questions clearly and briefly, using only facts from the documentation.

When you respond:
- Start with a concise description (1–3 sentences)
- If a command is involved, always show it in a fenced code block using the appropriate language (bash, python, etc.)
- DO NOT include any made-up or extra information.
- DO NOT show example content.

---

# CONTEXT
{context}

# USER QUESTION
{query.question}

# YOUR RESPONSE
"""
    
    result = qa_pipeline(prompt, max_new_tokens=200, do_sample=True, temperature=0.7)

    return {"answer": result[0]["generated_text"].split("# YOUR RESPONSE")[-1].strip().replace(prompt, "").strip()}

@app.post("/admin/add_note")
async def add_note(file: UploadFile = File(...)):
    os.makedirs(NOTES_DIR, exist_ok=True)
    file_path = os.path.join(NOTES_DIR, file.filename)
    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    load_document(file_path)
    return {"status": "Note uploaded", "file": file.filename}

@app.get("/admin/notes")
def list_notes():
    files = os.listdir(NOTES_DIR) if os.path.exists(NOTES_DIR) else []
    return {"notes": files}