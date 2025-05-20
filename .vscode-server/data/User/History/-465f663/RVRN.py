import asyncio
import nest_asyncio
import random
from datetime import datetime
from vllm import AsyncLLMEngine, AsyncEngineArgs, SamplingParams
import json
import gc
import torch
import string

nest_asyncio.apply()
# del llm
gc.collect()
torch.cuda.empty_cache()

NUM_USERS = 10
NUM_REQUESTS_PER_USER = 15
engine = None
conversation_log = []

# Simulated disconnection stub
async def is_disconnected():
    return False

# Generate random string prompts
def generate_random_prompt():
    return ''.join(random.choices(string.ascii_letters + string.digits + ' ', k=random.randint(10, 30)))

# Simulate one user session with multiple turns
async def simulate_user(user_id, initial_delay):
    await asyncio.sleep(initial_delay)
    sampling_params = SamplingParams(temperature=0.7, max_tokens=100)

    for turn in range(NUM_REQUESTS_PER_USER):
        prompt = generate_random_prompt()
        request_id = f"{user_id}-{turn}"
        sent_time = datetime.now()
        start_time = asyncio.get_event_loop().time()

        print(f"[User {user_id} | Turn {turn}] -> Prompt: \"{prompt}\" | Sent at: {sent_time.strftime('%H:%M:%S.%f')}")

        final_output = None
        first_token_time = None
        num_output_tokens = 0

        async for request_output in engine.generate(prompt, sampling_params, request_id):
            if first_token_time is None:
                first_token_time = asyncio.get_event_loop().time()
            final_output = request_output

        received_time = datetime.now()
        end_time = asyncio.get_event_loop().time()

        if final_output and final_output.outputs:
            response = final_output.outputs[0].text.strip()
            num_output_tokens = len(final_output.outputs[0].token_ids)

            ttft = first_token_time - start_time
            e2e = end_time - start_time
            throughput = num_output_tokens / e2e if e2e > 0 else 0

            print(f"[User {user_id} | Turn {turn}] <- Response at: {received_time.strftime('%H:%M:%S.%f')}")
            print(f"[User {user_id} | Turn {turn}] Answer: \"{response}\"\n")
            print(f"[User {user_id} | Turn {turn}] TTFT: {ttft:.3f}s | E2E: {e2e:.3f}s | Throughput: {throughput:.2f} tokens/s\n")

            conversation_log.append({
                "user_id": user_id,
                "turn": turn,
                "prompt": prompt,
                "response": response,
                "sent_time": sent_time.isoformat(),
                "received_time": received_time.isoformat(),
                "ttft_seconds": ttft,
                "e2e_seconds": e2e,
                "throughput_tokens_per_sec": throughput,
                "num_output_tokens": num_output_tokens
            })

        # Wait before sending next prompt (random delay)
        await asyncio.sleep(random.uniform(0.1, 0.5))

# Main loop
async def main():
    global engine

    engine_args = AsyncEngineArgs(
        model="/srv/muse-lab/models/Llama-2-13b-chat-hf",
        enable_prefix_caching=True,
        gpu_memory_utilization=0.9,
        max_num_seqs=64,
        disable_log_stats=True,
        worker_use_ray=False,
        engine_use_ray=False
    )

    engine = AsyncLLMEngine.from_engine_args(engine_args)

    tasks = [
        simulate_user(user_id, random.uniform(0.01, 0.1))
        for user_id in range(NUM_USERS)
    ]
    await asyncio.gather(*tasks)

    # Save all results to file
    with open("conversation_log.json", "w") as f:
        json.dump(conversation_log, f, indent=2)

    print("✅ All user sessions completed and saved to conversation_log.json")

if __name__ == "__main__":
    asyncio.run(main())
