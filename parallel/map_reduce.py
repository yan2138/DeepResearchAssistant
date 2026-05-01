import asyncio
import time
from openai import AsyncOpenAI
import os
from dotenv import load_dotenv

load_dotenv()
aclient = AsyncOpenAI(
    base_url="https://api.deepseek.com/v1",
    api_key=os.getenv("DEEPSEEK_API_KEY")
)

async def decompose(question):
    r = await aclient.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role":"user","content":f"Split into 3-5 independent sub-questions: {question}"}]
    )
    return [s.strip() for s in r.choices[0].message.content.split("\n") if s.strip()]

async def best_of_n(sub_q, n=3):
    tasks = [aclient.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role":"user","content":sub_q}]
    ) for _ in range(n)]
    candidates = await asyncio.gather(*tasks, return_exceptions=True)
    valid = [c for c in candidates if not isinstance(c, Exception)]
    best = valid[0].choices[0].message.content if valid else "No answer"
    return best

async def map_reduce(question):
    start = time.time()
    sub_qs = await decompose(question)
    print("Sub-questions:", sub_qs)
    answers = await asyncio.gather(*[best_of_n(q) for q in sub_qs])
    print(f"Parallel time: {time.time()-start:.2f}s")

    final = await aclient.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role":"user","content":f"Combine into a research brief: {answers}"}]
    )
    return final.choices[0].message.content