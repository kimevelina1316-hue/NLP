# Практическая работа №6 — клиент для локальной языковой модели с инструментом fetchURL

## Цель работы

Разработать Python-клиент для локальной языковой модели, запущенной через vLLM. Клиент использует LangChain и предоставляет модели инструмент `fetchURL` для получения содержимого веб-страниц.

## Окружение

- Сервер: `rtx.marigostra.ru` (RTX 4090, Ubuntu 22.04)
- vLLM: `vllm/vllm-openai-cpu:latest` (CPU-режим из-за отсутствия nvidia-container-toolkit)
- Модель: `Qwen/Qwen2.5-7B-Instruct`
- Python: 3.10
- LangChain: 0.3.27

## Запуск vLLM

```bash
./start-vllm.sh
