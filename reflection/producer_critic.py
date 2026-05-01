import json
import difflib
from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(
    base_url="https://api.deepseek.com/v1",
    api_key=os.getenv("DEEPSEEK_API_KEY")
)

def critic_evaluate(text):
    prompt = """
You are a strict reviewer. Rate from 0-10, output JSON only:
{"factual":0-10,"complete":0-10,"consistent":0-10,"tone":0-10,"supported":0-10,"suggestions":"..."}
"""
    r = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role":"system","content":prompt},{"role":"user","content":text}],
        response_format={"type":"json_object"}
    )
    return json.loads(r.choices[0].message.content)

def reflect_loop(initial_draft, max_iter=3):
    draft = initial_draft
    threshold = 8
    for i in range(max_iter):
        score = critic_evaluate(draft)
        total = sum(score[k] for k in ["factual","complete","consistent","tone","supported"]) /5
        print(f"Iteration {i+1} | Average Score: {total:.1f}")
        if total >= threshold:
            break
        draft = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role":"user","content":f"Improve this: {draft}\nSuggestions: {score}"}]
        ).choices[0].message.content

    diff = difflib.unified_diff(initial_draft.splitlines(), draft.splitlines(), lineterm="")
    print("\n=== CHANGES BETWEEN VERSIONS ===")
    print("\n".join(list(diff)))
    return draft, []