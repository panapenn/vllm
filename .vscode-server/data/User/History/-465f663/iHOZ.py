import asyncio
import time
import random
import string
import json
from datetime import datetime

from tqdm.asyncio import tqdm
from typing import Optional

from transformers import AutoProcessor
from vllm import AsyncEngineArgs, SamplingParams
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.user_metadata import UserMetadata
from vllm import RequestOutput as vllmRequestOutput
from vllm.user_monitor import UserMonitor

# === CONFIGURATION ===
MODEL_PATH = "/srv/muse-lab/models/Llama-2-13b-chat-hf"
NUM_USERS = 5
REQUESTS_PER_USER = 3
GPU_UTIL = 0.9
SWAP_SPACE = 0

# === GLOBAL ===
llm = None
processor = None
user_monitor = UserMonitor()


def random_prompt(min_len=20, max_len=100):
    length = random.randint(min_len, max_len)
    return ''.join(random.choices(string.ascii_letters + ' ', k=length))


async def send_request(user_id: str, prompt: str, slo: float = None) -> dict:
    start_ts = time.time()

    # Record and check for duplicate prompt usage
    user_monitor.record_request(user_id, prompt)
    is_attacker = user_monitor.is_attacker(user_id)
    if is_attacker:
        print(f"[ALERT] User '{user_id}' sent the same request twice: '{prompt}'")

    sampling_params = SamplingParams(
        temperature=0.7,
        max_tokens=100,
        top_p=0.95,
        ignore_eos=True
    )

    formatted_prompt = f"<s>[INST] {prompt} [/INST]"
    final_prompt = {
        "prompt": formatted_prompt
    }

    final_output: Optional[vllmRequestOutput] = None
    user_metadata = UserMetadata(uid=user_id, slo=slo)

    request_id = f"{user_id}_{int(start_ts * 1000)}_{random.randint(0, 9999)}"

    async for output in llm.generate(final_prompt, sampling_params, request_id=request_id, user_md=user_metadata):
        final_output = output

    end_ts = time.time()

    return {
        "user_id": user_id,
        "slo": slo,
        "prompt": prompt,
        "response": final_output.outputs[0].text if final_output else "",
        "start_time": start_ts,
        "end_time": end_ts,
        "duration": end_ts - start_ts,
        "num_output_tokens": len(final_output.outputs[0].token_ids) if final_output else 0,
        "is_attacker": is_attacker
    }




async def main():
    global llm

    engine_args = AsyncEngineArgs(
        model=MODEL_PATH,
        gpu_memory_utilization=GPU_UTIL,
        swap_space=SWAP_SPACE,
        disable_log_stats=False,
        enable_prefix_caching=True
    )

    llm = AsyncLLM.from_engine_args(engine_args)

    all_tasks = []
    # Generate a shared prompt to simulate duplicate request
    duplicate_prompt = "Hello"

    for user_index in range(NUM_USERS):
        user_id = f"user_{user_index + 1}"
        for request_index in range(REQUESTS_PER_USER):
            # Make user_1 send the same prompt twice
            if user_id == "user_1" and request_index < 2:
                prompt = duplicate_prompt
            else:
                prompt = random_prompt()

            delay = random.uniform(0.1, 1.0)
            slo = 0.0
            all_tasks.append((user_id, prompt, delay, slo))

    pending_requests = []
    for user_id, prompt, delay, slo in all_tasks:
        await asyncio.sleep(delay)  # simulate staggered user load
        pending_requests.append(send_request(user_id, prompt, slo))

    results = []
    progress = tqdm(total=len(pending_requests), desc="Processing requests")

    for completed in asyncio.as_completed(pending_requests):
        result = await completed
        results.append(result)
        progress.update(1)

    progress.close()

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    filename = f"llm_text_benchmark_{timestamp}.json"

    with open(filename, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Saved output to {filename}")


if __name__ == '__main__':
    asyncio.run(main())
