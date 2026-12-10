import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
print(f"Key check: {api_key[:10] if api_key else 'KEY NOT FOUND'}...")

if not api_key:
    print("ERROR: GEMINI_API_KEY .env file mein nahi mili!")
    exit()

client = OpenAI(
    api_key=api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

try:
    print("API call testing...")
    response = client.chat.completions.create(
        model="gemini-1.5-flash", # Sabse stable free model
        messages=[{"role": "user", "content": "Say 'API is working' in JSON format: {\"status\": \"ok\"}"}],
        response_format={"type": "json_object"}
    )
    print("\n✅ SUCCESS! API Response:")
    print(response.choices[0].message.content)
except Exception as e:
    print(f"\n❌ API FAILED: {type(e).__name__}")
    print(f"Error Details: {str(e)}")