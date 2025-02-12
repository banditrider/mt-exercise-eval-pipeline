import os

from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Access environment variables
openai_api_key = os.getenv("OPENAI_API_KEY")
anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")
default_model = os.getenv("DEFAULT_MODEL")
temperature = float(os.getenv("TEMPERATURE", 0.7))
max_tokens = int(os.getenv("MAX_TOKENS", 2000))
