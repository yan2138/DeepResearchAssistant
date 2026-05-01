import asyncio
from router.supervisor import route_question
from parallel.map_reduce import map_reduce
from reflection.producer_critic import reflect_loop

async def full_pipeline(question: str):
    print("=== 1. ROUTING CLASSIFICATION ===")
    route_result = route_question(question)
    print(route_result)

    if route_result["domain"] == "fallback":
        return "Sorry, cannot process this question."

    print("\n=== 2. PARALLEL RESEARCH (Map-Reduce + Best-of-N) ===")
    draft = await map_reduce(question)

    print("\n=== 3. REFLECTION LOOP (Producer-Critic) ===")
    final, scores = reflect_loop(draft)
    return final

if __name__ == "__main__":
    user_question = input("Enter research question: ")
    result = asyncio.run(full_pipeline(user_question))
    print("\n=== FINAL RESEARCH BRIEF ===")
    print(result)

    input("\nPress Enter to exit...")