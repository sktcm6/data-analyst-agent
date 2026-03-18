import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")
UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "app", "uploads")
FAISS_INDEX_PATH = os.path.join(os.path.dirname(__file__), "faiss_index")