import os
import frontmatter
from langchain.document_loaders import TextLoader
from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

SOURCE_DIR = "./notes_md/_wadcoms"         # folder with your .md files
CHROMA_DIR = "./chroma_index"  # persistent index directory
COLLECTION_NAME = "notes"

def list_to_string(lst, label):
    if not lst:
        return ""
    lst = [str(x).strip() for x in lst if x]
    return f"\n\n**{label}:**\n- " + "\n- ".join(lst) if lst else ""

def parse_frontmatter(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        post = frontmatter.load(f)

    description = post.get("description", "")
    command = post.get("command", "")
    
    # Collect structured metadata
    items = post.get('items', [])
    services = post.get('services', [])
    attack_types = post.get('attack_types', [])
    os_name = post.get('OS', [])
    references = post.get('references', [])
    
    file_name = os.path.basename(file_path)

    if not description and not command:
        return []  # skip empty ones

    combined_text = f"Description:\n{description}\n\nCommand:\n{command}"
    combined_text += list_to_string(items, "🔍 Items")
    combined_text += list_to_string(services, "🧩 Services")
    combined_text += list_to_string(attack_types, "🎯 Attack Types")
    combined_text += list_to_string(os_name, "💻 OS")
    combined_text += list_to_string(references, "📚 References")
    print(combined_text)
    return [Document(page_content=combined_text, metadata={"source": file_name})]

def load_document(file_path):
    EMBED_MODEL = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=100)
    docs = splitter.split_documents(parse_frontmatter(file_path))

    Chroma.from_documents(docs, EMBED_MODEL, persist_directory=CHROMA_DIR).persist()
    print(f"✅ Indexed and persisted {len(docs)} chunks from {file_path}")

def load_documents(source_dir):
    documents = []
    for filename in os.listdir(source_dir):
        if filename.endswith(".md"):
            file_path = os.path.join(source_dir, filename)
            documents.extend(parse_frontmatter(file_path))
    return documents

def main():
    print("📚 Loading and splitting documents...")
    documents = load_documents(SOURCE_DIR)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=100)
    docs = text_splitter.split_documents(documents)

    print("🧠 Creating embeddings...")
    embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    print("💾 Saving to ChromaDB...")
    Chroma.from_documents(docs, embedding, persist_directory=CHROMA_DIR).persist()

    print("✅ ChromaDB index built at:", CHROMA_DIR)

if __name__ == "__main__":
    main()
