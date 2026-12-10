# Практическая работа №6 — клиент для локальной языковой модели с инструментом fetchURL

## Цель работы

Разработать Python-клиент для локальной языковой модели, запущенной через vLLM. Клиент использует LangChain и предоставляет модели инструмент `fetchURL` для получения содержимого веб-страниц.

## Реализация
  - Модель: Qwen/Qwen2.5-7B-Instruct.
  - Сервер: vLLM в Docker (CPU-режим на удалённом сервере rtx.marigostra.ru с RTX 4090, Ubuntu 22.04), OpenAI-совместимый API.
  - Клиент: Python 3.10, LangChain 0.3.27, LangChain OpenAI 0.3.28, память диалога.
  - Инструмент: fetchURL — принимает HTTP(S)-адрес, выполняет GET-запрос и возвращает текст страницы модели.
  - Бинарные файлы: при явно бинарном Content-Type инструмент не передаёт содержимое файла, а предлагает модели подумать ещё раз.
  - Модель самостоятельно выбирает момент вызова fetchURL; Python выполняет запрос и возвращает результат модели для формирования ответа.

## Запуск

### 1. Сервер vLLM

```bash
docker run --rm --name vllm -d --ipc=host -p 8000:8000 \
    -v /tmp/huggingface:/root/.cache/huggingface \
    vllm/vllm-openai-cpu:latest \
    --model Qwen/Qwen2.5-7B-Instruct --max-model-len 4096 \
    --gpu-memory-utilization 0.50 --enforce-eager \
    --enable-auto-tool-choice --tool-call-parser hermes
```

### 2. Проверка API
```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" -H "Authorization: Bearer dummy" \
  -d '{"model":"Qwen/Qwen2.5-7B-Instruct","messages":[{"role":"user","content":"Hello!"}]}'
```
### 3. Клиент
```bash
pip3 install --user -r requirements.txt
python3 lab6_client.py
```
## Тесты
 1. HTML: What is on the website https://example.com? → модель вызывает fetchURL, получает текст, пересказывает.
 
 2. Без тула: What is the capital of France? → модель отвечает сама: "The capital of France is Paris."
    
 3. Бинарный файл: PNG-ссылка → fetchURL возвращает "This is binary content...", модель предлагает текстовый URL.

## Результаты
 - vLLM отвечает на /v1/models и /v1/chat/completions
 - Модель корректно вызывает fetchURL для HTML, не вызывает для общих вопросов, обрабатывает бинарный контент через проверку Content-Type

## Примечания
 - CPU-режим (на сервере не установлен nvidia-container-toolkit);
 - Ответ модели на CPU: 20–40 секунд
 - Размер текста от fetchURL ограничен 2000 символами
 - Остановка: docker stop vllm

