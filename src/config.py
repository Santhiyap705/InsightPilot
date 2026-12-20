import os
from dotenv import load_dotenv

load_dotenv()


def get_settings() -> dict[str, str | None]:
    return {
        "gemini_api_key": os.getenv("GEMINI_API_KEY"),
        "db_path": os.getenv("DB_PATH", "sales.db"),
    }
