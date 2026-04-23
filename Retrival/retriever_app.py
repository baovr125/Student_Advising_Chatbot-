import json
import os
import time
from llama_index.core import Settings, VectorStoreIndex, QueryBundle
from llama_index.core.schema import TextNode
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.postprocessor import LLMRerank
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.chat_engine import CondensePlusContextChatEngine
from llama_index.retrievers.bm25 import BM25Retriever

# Import các thành phần mới nhất
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# ==========================================
# 1. CẤU HÌNH HỆ THỐNG
# ==========================================
# Điền API Key của bạn
os.environ["GOOGLE_API_KEY"] = "#"

# Sử dụng Gemini 2.5 Flash làm bộ não xử lý ngôn ngữ
# Settings.llm = GoogleGenAI(model="gemini-3-pro")
# Settings.llm = GoogleGenAI(model="gemini-1.5-pro-002")
Settings.llm = GoogleGenAI(model="gemini-2.5-flash") 
# Settings.llm = GoogleGenAI(model="gemini-2.0-flash")

# Sử dụng Local Embedding để chạy offline, tránh lỗi Quota 429
print("-> Đang khởi tạo mô hình Embedding cục bộ (vui lòng đợi)...")
Settings.embed_model = HuggingFaceEmbedding(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# ==========================================
# 2. HÀM NẠP DỮ LIỆU
# ==========================================
def load_nodes_from_json(json_path):
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Không tìm thấy file tại: {json_path}")
        
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    nodes = []
    for item in data:
        metadata = item.get("metadata", {})
        raw_text = item.get("text", "")
        
        # Tạo search_context từ QA và Summary để tăng độ chính xác tìm kiếm
        llm_summary = metadata.get("llm_summary", "")
        llm_qa = " ".join(metadata.get("llm_qa", []))
        search_text = f"Tóm tắt: {llm_summary}\nCâu hỏi liên quan: {llm_qa}"
        
        node = TextNode(text=raw_text)
        node.metadata = {
            "title": metadata.get("title", ""),
            "url": metadata.get("source_url", ""),
            "search_context": search_text
        }
        
        # Loại trừ metadata khỏi Prompt để tiết kiệm token
        node.excluded_llm_metadata_keys = ["search_context", "url"]
        node.excluded_embed_metadata_keys = ["url", "title"]
        
        nodes.append(node)
    return nodes

# ==========================================
# 3. THIẾT LẬP CHAT ENGINE (CÓ BỘ NHỚ)
# ==========================================
def create_chat_engine(nodes):
    print("-> Đang xây dựng chỉ mục tìm kiếm Hybrid...")
    index = VectorStoreIndex(nodes)
    
    # 1. Retriever tìm kiếm thô (Vector + BM25)
    vector_retriever = index.as_retriever(similarity_top_k=5)
    bm25_retriever = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=5)
    
    hybrid_retriever = QueryFusionRetriever(
        [vector_retriever, bm25_retriever],
        similarity_top_k=10,
        num_queries=1,
        mode="reciprocal_rerank",
        use_async=False
    )
    
    # 2. Reranker (Sử dụng Gemini để đánh giá lại kết quả)
    reranker = LLMRerank(choice_batch_size=5, top_n=3, llm=Settings.llm)
    
    # 3. Memory (Lưu trữ lịch sử chat)
    memory = ChatMemoryBuffer.from_defaults(token_limit=4500)
    
    # 4. System Prompt (Quy định nhân cách của Chatbot)
    system_prompt = (
        "Bạn là trợ lý ảo tư vấn học vụ chuyên nghiệp của trường Đại học Công nghiệp TP.HCM (IUH). "
        "Hãy dùng thông tin từ cẩm nang được cung cấp để trả lời sinh viên. "
        "Nếu thông tin không có trong cẩm nang, hãy trả lời: 'Rất tiếc, mình không tìm thấy thông tin này trong cẩm nang, bạn vui lòng liên hệ phòng đào tạo nhé'. "
        "Luôn trả lời lịch sự, thân thiện và xưng là 'mình' hoặc 'Ad' với 'bạn'."
    )
    
    # 5. Khởi tạo Chat Engine
    chat_engine = CondensePlusContextChatEngine.from_defaults(
        retriever=hybrid_retriever,
        node_postprocessors=[reranker],
        memory=memory,
        llm=Settings.llm,
        system_prompt=system_prompt,
        verbose=False # Đổi thành True nếu muốn xem quá trình Gemini 'suy nghĩ' ngầm
    )
    
    return chat_engine

# ==========================================
# 4. CHƯƠNG TRÌNH CHÍNH
# ==========================================
if __name__ == "__main__":
    # Đường dẫn file JSON của bạn
    DATA_PATH = r"G:\ChatBot\Code\Version1\DowLoad_Data\data_json2\camnang_enriched_chunks_data.json"
    
    try:
        nodes = load_nodes_from_json(DATA_PATH)
        print(f"-> Đã tải {len(nodes)} chunks dữ liệu.")
        
        chat_engine = create_chat_engine(nodes)
        
        print("\n" + "="*50)
        print("🤖 CHATBOT IUH SẴN SÀNG! (Gõ 'exit' để thoát)")
        print("="*50 + "\n")
        
        while True:
            user_msg = input("Sinh viên: ")
            
            if user_msg.lower() in ['exit', 'quit', 'thoát']:
                print("Chatbot: Chào bạn nhé, chúc bạn học tốt!")
                break
                
            if not user_msg.strip():
                continue
                
            # Gửi tin nhắn và nhận phản hồi
            response = chat_engine.chat(user_msg)
            
            print(f"\n🤖 Chatbot: {response.response}\n")
            print("-" * 30)
            
    except Exception as e:
        print(f"\n[LỖI]: {e}")