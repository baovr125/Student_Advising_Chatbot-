import os
import json
import textwrap
from llama_index.llms.ollama import Ollama
from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.chat_engine import CondensePlusContextChatEngine
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.postprocessor import LLMRerank

# --- 1. CẤU HÌNH LLM & EMBEDDING ---
# Sử dụng Qwen3:8b để chạy hoàn toàn trên GPU (8GB VRAM) của Legion 5
# Tốc độ sẽ nhanh hơn rất nhiều so với gpt-oss:20b
Settings.llm = Ollama(
    model="qwen3:8b", # qwen3:8b", # qwen2.5:3b
    request_timeout=120.0,
    context_window=4096
)


print("-> Đang khởi tạo mô hình Embedding cục bộ (vui lòng đợi)...")
Settings.embed_model = HuggingFaceEmbedding(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# --- 2. TẢI DỮ LIỆU JSON ---
# Bạn hãy kiểm tra lại đường dẫn này cho chính xác với máy của bạn
DATA_PATH = r"G:\ChatBot\Code\Version1\DowLoad_Data\data_json2\camnang_enriched_chunks_data.json"

try:
    with open(DATA_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    nodes = []
    for item in data:
        # Giữ lại text và metadata gốc
        node = TextNode(text=item.get("text", ""), metadata=item.get("metadata", {}))
        # Loại bỏ bớt metadata rác để tiết kiệm bộ nhớ cho Local LLM
        node.excluded_llm_metadata_keys = ["llm_summary", "llm_qa", "llm_custom"]
        nodes.append(node)
    print(f"-> Đã tải thành công {len(nodes)} chunks dữ liệu IUH.")
except Exception as e:
    print(f"[LỖI] Không tìm thấy file dữ liệu tại: {DATA_PATH}")
    exit()

# --- 3. XÂY DỰNG CHỈ MỤC TÌM KIẾM (HYBRID SEARCH) ---
index = VectorStoreIndex(nodes)
vector_retriever = index.as_retriever(similarity_top_k=5)
bm25_retriever = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=5)

# Kết hợp Vector (ngữ nghĩa) và BM25 (từ khóa)
retriever = QueryFusionRetriever(
    [vector_retriever, bm25_retriever],
    similarity_top_k=10,
    num_queries=1,
    mode="reciprocal_rerank",
    use_async=False
)

# Bộ lọc để LLM chấm điểm lại các đoạn văn bản (chọn ra 3 đoạn tốt nhất)
reranker = LLMRerank(choice_batch_size=5, top_n=3, llm=Settings.llm)

# Bộ nhớ hội thoại (Memory)
memory = ChatMemoryBuffer.from_defaults(token_limit=3000)

# --- 4. THIẾT LẬP CHAT ENGINE ---
chat_engine = CondensePlusContextChatEngine.from_defaults(
    retriever=retriever,
    node_postprocessors=[reranker],
    memory=memory,
    system_prompt=(
        "Bạn là Ad - nhân viên tư vấn học vụ ảo của Trường Đại học Công nghiệp TP.HCM (IUH). "
        "Nhiệm vụ: Giải đáp thắc mắc của sinh viên dựa trên dữ liệu cẩm nang IUH được cung cấp. "
        "Phong cách: Lịch sự, thân thiện, xưng hô 'mình' - 'bạn'. "
        "Quy tắc: Nếu thông tin không có trong cẩm nang, hãy trả lời là mình chưa rõ và hướng dẫn "
        "sinh viên liên hệ Văn phòng Đoàn hoặc Phòng Đào tạo tại Nhà A."
    )
)

# --- 5. CHƯƠNG TRÌNH CHÍNH (TERMINAL) ---
def start_app():
    os.system('cls' if os.name == 'nt' else 'clear')
    print("="*60)
    print("      🤖 CHATBOT TƯ VẤN HỌC VỤ IUH (LOCAL VERSION) 🤖")
    print("  Model: Qwen3:8b | Hardware: Legion 5 RTX GPU Accelerated")
    print("        Gõ 'exit' để thoát")
    print("="*60)

    while True:
        try:
            user_input = input("\nSinh viên: ").strip()
            
            if user_input.lower() in ['exit', 'quit', 'thoát']:
                print("\n🤖 Chatbot: Chào tạm biệt bạn nhé! Hẹn gặp lại tại trường.")
                break
            
            if not user_input:
                continue

            print("🤖 Ad đang tra cứu cẩm nang...", end="\r")
            
            # Gửi câu hỏi đến Chat Engine
            response = chat_engine.chat(user_input)
            
            # Hiển thị kết quả (Dùng textwrap để xuống dòng đẹp trong terminal)
            print(" " * 30, end="\r") # Xóa dòng thông báo chờ
            print("-" * 20)
            wrapped_text = textwrap.fill(response.response, width=80)
            print(f"🤖 Chatbot IUH:\n{wrapped_text}")
            print("-" * 20)

        except Exception as e:
            print(f"\n[LỖI]: {str(e)}")
            print("Gợi ý: Hãy đảm bảo bạn đã mở Ollama lên (ollama serve).")

if __name__ == "__main__":
    start_app()