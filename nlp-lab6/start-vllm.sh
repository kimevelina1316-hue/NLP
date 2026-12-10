#!/bin/bash
# Запуск vLLM в CPU-режиме
docker run --rm --name vllm -d --ipc=host -p 8000:8000 \
    -v /tmp/huggingface:/root/.cache/huggingface \
    vllm/vllm-openai-cpu:latest \
    --model Qwen/Qwen2.5-7B-Instruct \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.50 \
    --enable-auto-tool-choice \
    --tool-call-parser hermes \
    --enforce-eager

echo "vLLM запущен. Ждём загрузки модели..."
echo "Следите за логами: docker logs -f vllm"

