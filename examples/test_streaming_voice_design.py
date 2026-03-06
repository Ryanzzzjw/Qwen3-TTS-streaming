# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import time

import numpy as np
import soundfile as sf
import torch

from qwen_tts import Qwen3TTSModel


def log_time(start, operation):
    elapsed = time.time() - start
    print(f"[{elapsed:.2f}s] {operation}")
    return time.time()


def main():
    total_start = time.time()
    device = "cuda:0"
    model_path = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign/"

    start = time.time()
    model = Qwen3TTSModel.from_pretrained(
        model_path,
        device_map=device,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )
    start = log_time(start, "Load VoiceDesign model")

    text = "哥哥，你回来啦，人家等了你好久好久了，要抱抱！"
    instruct = "体现撒娇稚嫩的萝莉女声，音调偏高且起伏明显，营造出黏人、做作又刻意卖萌的听觉效果。"
    language = "Chinese"

    print("\n--- Standard generation ---")
    torch.cuda.synchronize()
    start = time.time()
    wavs, sr = model.generate_voice_design(
        text=text,
        language=language,
        instruct=instruct,
    )
    torch.cuda.synchronize()
    standard_time = time.time() - start
    print(f"[{standard_time:.2f}s] Standard generate ({len(text)} chars)")
    sf.write("voice_design_standard.wav", wavs[0], sr)

    print("\n--- Streaming generation ---")
    torch.cuda.synchronize()
    start = time.time()
    chunks = []
    first_chunk_time = None
    chunk_count = 0

    for chunk, chunk_sr in model.stream_generate_voice_design(
        text=text,
        language=language,
        instruct=instruct,
        emit_every_frames=8,
        decode_window_frames=80,
        overlap_samples=512,
    ):
        chunk_count += 1
        chunks.append(chunk)
        if first_chunk_time is None:
            first_chunk_time = time.time() - start
            print(f"[{first_chunk_time:.2f}s] First chunk received ({len(chunk)} samples)")

    torch.cuda.synchronize()
    streaming_time = time.time() - start
    print(f"[{streaming_time:.2f}s] Streaming complete ({chunk_count} chunks)")

    final_audio = np.concatenate(chunks)
    sf.write("voice_design_streaming.wav", final_audio, chunk_sr)

    print("\n--- Summary ---")
    print(f"Standard generation: {standard_time:.2f}s")
    print(f"Streaming first chunk: {first_chunk_time:.2f}s")
    print(f"Streaming total: {streaming_time:.2f}s")
    print(f"Latency improvement: {standard_time - first_chunk_time:.2f}s faster to first audio")
    print(f"\n[{time.time() - total_start:.2f}s] TOTAL")


if __name__ == "__main__":
    main()
