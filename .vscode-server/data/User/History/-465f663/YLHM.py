import asyncio
import time
from vllm import LLM, SamplingParams
from vllm.core.block_manager import UserMetadata

# Instantiate the LLM
llm = LLM(model="meta-llama/Llama-2-7b-chat-hf")

# Sampling parameters
sampling_params = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=128)

# Prompt
base_prompt = "What is the capital of France?"

# Configuration
NUM_USERS = 5
REQUESTS_PER_USER = 3

# Async request function
async def send_request(user_id: str, request_id: str, prompt: str, slo: float = None) -> dict:
    start_ts = time.perf_counter()

    # Build user metadata (slo is required)
    user_metadata = UserMetadata(uid=user_id, slo=slo)

    # Generate output
    final_output = None
    async for output in llm.generate(prompt, sampling_params, request_id=request_id, user_md=user_metadata):
        final_output = output

    end_ts = time.perf_counter()

    return {
        "user_id": user_id,
        "slo": slo,
        "prompt": prompt,
        "response": final_output.outputs[0].text if final_output else "",
        "start_time": start_ts,
        "end_time": end_ts,
        "duration": end_ts - start_ts,
        "num_output_tokens": final_output.outputs[0].token_count if final_output else 0
    }

# Main coroutine
async def main():
    pending_requests = []

    for user_index in range(NUM_USERS):
        user_id = f"user_{user_index + 1}"
        for req_index in range(REQUESTS_PER_USER):
            prompt = base_prompt
            slo = None  # or a float like 0.5 if needed
            request_id = f"{user_id}_{req_index}"
            pending_requests.append(send_request(user_id, request_id, prompt, slo))

    results = await asyncio.gather(*pending_requests)

    for r in results:
        print(f"User: {r['user_id']}, Duration: {r['duration']:.3f}s, Tokens: {r['num_output_tokens']}, Response: {r['response']}")

# Entry point
if __name__ == "__main__":
    asyncio.run(main())
