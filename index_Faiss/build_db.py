import os
import json
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

# --- CẤU HÌNH ---
load_dotenv()

# Đường dẫn file JSON của bạn
JSON_PATH = r"G:\ChatBot\Code\Version1\DowLoad_Data\data_json2\camnang_enriched_chunks_data.json"
# Thư mục lưu Index mới
OUTPUT_DIR = r"G:\ChatBot\Code\Version1\DowLoad_Data\Vector_DB_LangChain"
# Model Embedding (Giữ nguyên model bạn thích)
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

def build_langchain_index():
    # 1. Load dữ liệu JSON
    print(f"📖 Đang đọc dữ liệu từ: {JSON_PATH}")
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    documents = []
    print(f"🔄 Đang xử lý {len(data)} chunks...")

    for item in data:
        # --- KỸ THUẬT TỐI ƯU RAG ---
        # Gộp các trường quan trọng vào nội dung để vector hóa
        
        # Lấy thông tin từ JSON
        text_content = item.get("text", "")
        meta = item.get("metadata", {})
        
        # Lấy tiêu đề do AI đặt (nếu có)
        title = meta.get("llm_title", meta.get("title", ""))
        
        # Lấy câu hỏi gợi ý (Rất tốt cho việc tìm kiếm câu hỏi tương tự)
        qa_list = meta.get("llm_qa", [])
        qa_text = "\n".join(qa_list) if isinstance(qa_list, list) else ""

        # Tạo nội dung phong phú cho Vector
        page_content = f"""
        Tiêu đề: {title}
        Nội dung chính: {text_content}
        Câu hỏi liên quan: {qa_text}
        """
        
        # Metadata sạch để hiển thị lên Web sau này
        clean_metadata = {
            "source": meta.get("source", ""),
            "title": title,
            "chunk_id": item.get("id")
        }

        # Tạo Document chuẩn LangChain
        doc = Document(page_content=page_content, metadata=clean_metadata)
        documents.append(doc)

    # 2. Tạo Vector DB
    print("🚀 Đang khởi tạo Embedding Model (HuggingFace)...")
    embeddings = HuggingFaceEmbeddings(model_name=MODEL_NAME)
    
    print(f"🧠 Đang Vector hóa {len(documents)} tài liệu (Chờ chút)...")
    vector_db = FAISS.from_documents(documents, embeddings)
    
    # 3. Lưu xuống ổ cứng
    vector_db.save_local(OUTPUT_DIR)
    print(f"✅ THÀNH CÔNG! Đã lưu Index chuẩn LangChain tại: {OUTPUT_DIR}")

if __name__ == "__main__":
    build_langchain_index()