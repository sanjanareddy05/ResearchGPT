import os

from groq import Groq
from dotenv import load_dotenv

load_dotenv()

client = Groq(
    api_key=os.getenv(
        "GROQ_API_KEY"
    )
)

def generate_answer(
        context,
        question
):

    prompt = f"""
You are a helpful research assistant.

Answer ONLY using the context.

If answer is not found,
say:
'I could not find that information.'

Context:
{context}

Question:
{question}
"""

    response = client.chat.completions.create(

        model="llama-3.3-70b-versatile",

        messages=[
            {
                "role":"user",
                "content":prompt
            }
        ],

        temperature=0.2
    )

    return response.choices[0].message.content