import os
from dotenv import load_dotenv

def load_config():
    load_dotenv()
    
    config = {
        "langsmith_project": os.getenv("LANGCHAIN_PROJECT", "day22-langsmith-lab"),
        "openai_endpoint": os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        "default_llm": "gpt-4o-mini", # có thể sửa theo model bạn dùng
        "embedding_model": "text-embedding-3-small"
    }
    
    if not os.getenv("LANGCHAIN_API_KEY"):
        print("⚠️ Warning: LANGCHAIN_API_KEY is not set. LangSmith tracing will fail.")
        
    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️ Warning: OPENAI_API_KEY is not set. LLM calls will fail.")
        
    return config

if __name__ == "__main__":
    cfg = load_config()
    print("✅ Config loaded successfully")
    print(f"   LangSmith project : {cfg['langsmith_project']}")
    print(f"   OpenAI endpoint   : {cfg['openai_endpoint']}")
    print(f"   Default LLM model : {cfg['default_llm']}")
    print(f"   Embedding model   : {cfg['embedding_model']}")
