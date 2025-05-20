import asyncio
import time

from datetime import datetime
from tqdm.asyncio import tqdm
from typing import Optional

from transformers import AutoProcessor
from vllm import AsyncEngineArgs, SamplingParams
from vllm.assets.video import VideoAsset
from vllm.v1.engine.async_llm import AsyncLLM
from vllm import RequestOutput as vllmRequestOutput
from vllm.user_metadata import UserMetadata

from llmperf.config.approaches import get_approach_by_name
from llmperf.config.models import get_model_by_name
from llmperf.config.workloads import get_workload_by_name, Request
from llmperf.postprocessing.output import RequestOutput, ExperimentOutput
from llmperf.utils import load_image

# Global Variables
llm = None
processor = None
iso_stats = None

def get_iso_stats():
    # Read static results and get modality tokens and output tokens
    text_iso = ExperimentOutput(id="text-static-text-mistral-iso-20250107-125738")
    text_iso.load()
    image_iso = ExperimentOutput(id="image-static-image-mistral-iso-20250107-125738")
    image_iso.load()
    video_iso = ExperimentOutput(id="video-static-video-mistral-iso-20250107-222022")
    video_iso.load()
    audio_iso = ExperimentOutput(id="audio-static-audio-qwen-iso-20250107-210445")
    audio_iso.load()

    text_id_pool = { o.id for o in text_iso.request_outputs }
    image_id_pool = { o.id for o in image_iso.request_outputs }
    video_id_pool = { o.id for o in video_iso.request_outputs }
    audio_id_pool = { o.id for o in audio_iso.request_outputs }

    iso_outputs = { o.id: o for o in text_iso.request_outputs + image_iso.request_outputs + video_iso.request_outputs + audio_iso.request_outputs }

    return {
        "text_id_pool": text_id_pool,
        "image_id_pool": image_id_pool,
        "video_id_pool": video_id_pool,
        "audio_id_pool": audio_id_pool,
        "iso_outputs": iso_outputs
    }

async def send_request(request: Request, timestamp: float) -> Optional[vllmRequestOutput]:
    
    await asyncio.sleep(timestamp)

    text_id_pool = iso_stats["text_id_pool"]
    image_id_pool = iso_stats["image_id_pool"]
    video_id_pool = iso_stats["video_id_pool"]
    iso_outputs = iso_stats["iso_outputs"]

    sampling_params = SamplingParams(
        ignore_eos=True,
        max_tokens=iso_outputs[request.id].decode_tokens_cnt
    )

    # Handle modalities properly
    if request.id in text_id_pool:
        prompt = [
            {"role": "user", "content": request.input}
        ]
        formatted_prompt = processor.apply_chat_template(prompt, add_generation_prompt=True, tokenize=False)
        final_prompt = {
            "prompt": formatted_prompt
        }
    
    if request.id in image_id_pool:
        prompt = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": request.input}
                ]
            }
        ]
        formatted_prompt = processor.apply_chat_template(
            prompt,
            add_generation_prompt=True,
            tokenize=False
        )
        
        image = load_image(request.modality_path)

        final_prompt = {
            "prompt": formatted_prompt,
            "multi_modal_data": {"image": image}
        }
    
    if request.id in video_id_pool:
        prompt = [
            {
                "role": "user",
                "content": [
                    {"type": "video"},
                    {"type": "text", "text": request.input}
                ]
            }
        ]
        formatted_prompt = processor.apply_chat_template(
            prompt,
            add_generation_prompt=True,
            tokenize=False
        )
        
        if request.modality_size["duration"] < 45:
            num_frames = 16
        elif request.modality_size["duration"] < 90:
            num_frames = 32
        else:
            num_frames = 64
        
        video = VideoAsset(name=request.modality_path, num_frames=num_frames).np_ndarrays

        final_prompt = {
            "prompt": formatted_prompt,
            "multi_modal_data": {"video": video}
        }
    
    final_output: Optional[vllmRequestOutput] = None
    async for output in llm.generate(final_prompt, sampling_params, request.id, user_md=UserMetadata(uid="konpap", slo=0.15) ):
        final_output = output

    assert final_output is not None

    return final_output

async def main():
    START_TIME = datetime.now().strftime("%Y%m%d-%H%M%S")

    GPU_UTIL = 0.95
    SWAP_SPACE = 0
    approach = get_approach_by_name("Vanilla vLLM")
    model = get_model_by_name("LLaVA-Onevision-7b")
    workload = get_workload_by_name("Rock - Pebbles - Sand with Poisson 6.0 45%-35%-20%")

    try:
        outputs = []
        global iso_stats
        iso_stats = get_iso_stats()

        engine_args = AsyncEngineArgs(
            model=model.path,
            gpu_memory_utilization=GPU_UTIL,
            swap_space=SWAP_SPACE,
            scheduling_policy=approach.scheduling_policy,
            disable_log_stats = False,
            max_model_len=model.max_model_len
        )

        global llm
        llm = AsyncLLM.from_engine_args(engine_args)

        global processor
        processor = AutoProcessor.from_pretrained(model.path)

        workload.load()
        requests = workload.requests[:2]
        timestamps = workload.timestamps[:2]

        start_time = time.time()

        pending_requests = [
            send_request(request, ts) for request, ts in zip(requests, timestamps)
        ]

        request_outputs = []
        progress = tqdm(total=len(pending_requests), desc="Processing requests")

        for completed_req_output in asyncio.as_completed(pending_requests):
            req_output = await completed_req_output
            request_outputs.append(req_output)
            progress.update(1)

        progress.close()

        # request_outputs =  await asyncio.gather(*pending_requests)

        for req_output in request_outputs:
            modality_token_index = -1
            if req_output.request_id in iso_stats["image_id_pool"]:
                modality_token_index = model.image_token_index
            if req_output.request_id in iso_stats["video_id_pool"]:
                modality_token_index = model.video_token_index
            
            outputs.append(
                RequestOutput.from_vllm_output(
                    req_output.request_id, req_output, modality_token_index
                )
            )
    
    finally:
        now = time.time()
        elapsed_time = now - start_time

        experiment_output = ExperimentOutput(
            id=f"{workload.alias}-{model.alias}-{approach.alias}-{START_TIME}",
            elapsed_time=elapsed_time,
            request_outputs=outputs
        )
        experiment_output.save()
        print(f"Saved {experiment_output.id}")

if __name__ == '__main__':
    asyncio.run(main())
    