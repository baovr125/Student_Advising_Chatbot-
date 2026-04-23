import os
import json
import textwrap
from llama_index.llms.ollama import Ollama
from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.chat_engine import CondensePlusContextChatEngine

# --- 1. CẤU HÌNH TỐI ƯU CHO LEGION 5 (GPU 8GB) ---
Settings.llm = Ollama(
    model="qwen3:8b", # Hoặc qwen2.5:3b nếu muốn nhanh hơn nữa
    request_timeout=120.0,
    additional_kwargs={"num_gpu": 99} # Ép nạp tối đa vào GPU
)

print("-> Đang khởi tạo Embedding cục bộ...")
Settings.embed_model = HuggingFaceEmbedding(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# --- 2. TẢI DỮ LIỆU & XỬ LÝ METADATA ---
DATA_PATH = r"G:\ChatBot\Code\Version1\DowLoad_Data\data_json2\camnang_enriched_chunks_data.json"

try:
    with open(DATA_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    nodes = []
    for item in data:
        metadata = item.get("metadata", {})
        # QUAN TRỌNG: Đảm bảo source_url có trong metadata
        node = TextNode(text=item.get("text", ""), metadata=metadata)
        
        # Cấu hình để LLM thấy được source_url nhưng không thấy các thứ rác khác
        node.excluded_embed_metadata_keys = ["source_url", "page", "llm_summary"]
        node.excluded_llm_metadata_keys = ["page", "llm_summary", "llm_qa"] 
        
        nodes.append(node)
    print(f"-> Đã tải {len(nodes)} chunks dữ liệu.")
except Exception as e:
    print(f"[LỖI] File: {e}")
    exit()

# --- 3. INDEX & CHAT ENGINE (BỎ RERANKER ĐỂ CHẠY NHANH) ---
index = VectorStoreIndex(nodes)

# Tăng số lượng ngữ cảnh lên một chút để lấy được nhiều link hơn
retriever = index.as_retriever(similarity_top_k=3)

memory = ChatMemoryBuffer.from_defaults(token_limit=2000)

# PROMPT MỚI: Yêu cầu LLM trích dẫn link
SYSTEM_PROMPT = (
    "Bạn là Ad - tư vấn viên học vụ IUH. "
    "Khi trả lời, bạn phải căn cứ vào thông tin được cung cấp. "
    "ĐẶC BIỆT: Cuối câu trả lời, hãy liệt kê các nguồn tham khảo dưới dạng danh sách từ metadata 'source_url' "
    "để sinh viên có thể tự tra cứu lại. "
    "Ví dụ: 'Chi tiết xem tại: https://camnang.iuh.edu.vn/...'"
)

chat_engine = CondensePlusContextChatEngine.from_defaults(
    retriever=retriever,
    memory=memory,
    system_prompt=SYSTEM_PROMPT
)

# --- 4. GIAO DIỆN TERMINAL ---
def start_app():
    os.system('cls' if os.name == 'nt' else 'clear')
    print("="*60)
    print("🤖 CHATBOT IUH - TRÍ TUỆ NHÂN TẠO CỤC BỘ (CÓ TRÍCH DẪN LINK)")
    print("="*60)

    while True:
        user_input = input("\nSinh viên: ").strip()
        if user_input.lower() in ['exit', 'thoát']: break
        if not user_input: continue

        print("🤖 Ad đang tra cứu...", end="\r")
        try:
            # Truy vấn
            response = chat_engine.chat(user_input)
            
            print(" " * 30, end="\r")
            print("-" * 30)
            # Hiển thị kết quả kèm link
            print(f"🤖 Ad trả lời:\n{response.response}")
            print("-" * 30)
        except Exception as e:
            print(f"\n[LỖI]: {str(e)}")

if __name__ == "__main__":
    start_app()