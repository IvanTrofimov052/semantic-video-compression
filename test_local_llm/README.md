# test_local_llm — локальные LLM через MLX (Apple Silicon)

Тестовый стенд для запуска локальных LLM на MacBook Air M2 (16 ГБ) из Python.

## Установка (уже сделано)

```bash
python3 -m venv .venv
.venv/bin/pip install mlx-lm psutil
```

Модели хранятся в `~/.cache/huggingface/hub` (общий кэш HF).

## Использование

```bash
# один вопрос
.venv/bin/python test_llm.py ask "Explain video compression briefly."

# со стримингом и системным промптом
.venv/bin/python test_llm.py ask --stream --system "Answer in one paragraph." "What is entropy?"

# интерактивный чат с памятью диалога (exit — выход)
.venv/bin/python test_llm.py chat

# бенчмарк: 4 задачи, скорость, память
.venv/bin/python test_llm.py bench

# другая модель (любой mlx-community репозиторий или локальный путь):
.venv/bin/python test_llm.py --model mlx-community/Qwen3-0.6B-4bit ask "..."
```

## Результаты: Llama-3.2-1B-Instruct-4bit

| метрика | значение |
|---|---|
| скорость генерации | ~104–107 ток/с |
| скорость обработки промпта (после прогрева) | 280–670 ток/с |
| время загрузки модели | ~1.2–1.8 с |
| пиковая память MLX | 0.88 ГБ |
| RSS процесса | 1.20 ГБ |

- **Английский:** сильный результат для 1B — код, рассуждения, память диалога (мультитёрн «запомни имя» работает).
- **Русский:** слабый — модель не поддерживает RU официально: смешивает языки, повторяется, теряет контекст. Для русских задач Llama-3.2-1B не подходит.

## Вызов из своего кода

```python
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

model, tokenizer = load("mlx-community/Llama-3.2-1B-Instruct-4bit")
messages = [
    {"role": "system", "content": "Ты краткий ассистент."},
    {"role": "user", "content": "Что такое энтропия?"},
]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

sampler = make_sampler(temp=0.6, top_p=0.9)
for chunk in stream_generate(model, tokenizer, prompt, max_tokens=256, sampler=sampler):
    print(chunk.text, end="", flush=True)
    stats = chunk  # в последнем чанке: .generation_tps, .peak_memory, .finish_reason
```

## JSON-ответы (test_json.py)

Бенчмарк надёжности: 3 задачи (объект, вложенный объект с массивом, массив), 2 температурных режима, retry-паттерн.

| задача | temp=0 | temp=0.6 |
|---|---|---|
| scene_tags (объект) | 3/3 | 3/3 |
| objects_nested (вложенный) | 3/3 | 3/3 |
| array_output (массив) | 3/3 | 3/3 |

**Рецепт надёжного JSON от 1B-модели:**
1. Императивный промпт: `Return JSON with this exact schema: {...}. No other keys.`
   («Describe ... as JSON» провоцирует самодеятельность: лишние ключи, переизобретение структуры)
2. `temp=0` (или ≤0.2) для экстракции данных
3. Робастный парсинг ответа: `extract_json()` из test_json.py — снимает markdown-фенсы, ищет первый сбалансированный объект/массив ожидаемого типа
4. Проверка схемы: `check_schema(obj, spec)` — отсутствие ключей, типы, лишние ключи
5. Retry с фидбеком как последний рубеж — на 1B работает плохо (модель упрямится), лучше вкладываться в точный промпт

Замечания:
- при temp=0.6 и малом `max_tokens` модель может «разгуляться» и оборвать JSON — следи за `finish_reason == "length"`
- если нужна 100% гарантия схемы — constrained decoding (xgrammar поверх `logits_processors` в MLX, или GBNF-грамматики в llama.cpp); для пайплайна обычно хватает промпт+парсинг+валидация


## Вывод

**Выбранная модель: Llama-3.2-1B-Instruct-4bit** — английский покрывает задачи
(объяснения, код, рассуждения, мультитёрн), 104–107 ток/с на M2 при 0.9 ГБ памяти.
Русский язык для задач не требуется.

## Диск

Свободно ~1 ГБ. Модель Llama-3.2-1B занимает ~0.73 ГБ в `~/.cache/huggingface/hub`.
Если позже понадобится вторая модель — сначала почистить место
(кандидаты: Qwen3-0.6B-4bit ~0.35 ГБ, gemma-3-1b-it-4bit ~0.77 ГБ).
