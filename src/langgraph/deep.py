import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

TOKEN = os.getenv("CLOUDFLARE_API_TOKEN")
ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID")

llm = ChatOpenAI(
    model="@cf/qwen/qwen3.8-27b",
    api_key=TOKEN,
    base_url=(
        f"https://api.cloudflare.com/client/v4/accounts/"
        f"{ACCOUNT_ID}/ai/v1"
    ),
    temperature=1,
)

response = llm.invoke("what is the digital twin of a person?")
print(response.content)