# Enterprise Knowledge Assistant (RAG System)

[![CI](https://github.com/ProgKenhy/Enterprise_Knowledge_Assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/ProgKenhy/Enterprise_Knowledge_Assistant/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-green.svg)](https://fastapi.tiangolo.com/)
[![SQLAlchemy 2.0](https://img.shields.io/badge/SQLAlchemy-2.0-red.svg)](https://www.sqlalchemy.org/)
[![Prometheus](https://img.shields.io/badge/Monitoring-Prometheus-orange.svg)](https://prometheus.io/)
[![Grafana](https://img.shields.io/badge/Dashboards-Grafana-orange.svg)](https://grafana.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Production-ready RAG-система** для интеллектуального поиска по корпоративным документам. Загрузи PDF/DOCX/HTML/TXT → документ индексируется в фоне → задавай вопросы на естественном языке, получай ответы с источниками.

Multi-tenant архитектура с гибридным поиском (Dense + Sparse + RRF), полным observability-стеком и zero-config деплоем одной командой.

---

## 📸 Система в действии

### RAG-ответ на реальный запрос
![API Response](docs/screenshots/api-response.png)

*`POST /api/v1/chat` — запрос на русском языке, структурированный ответ с конкретными навыками из загруженного документа. 200 OK, uvicorn.*

### Swagger UI — полное REST API
![Swagger UI](docs/screenshots/swagger.png)

*Все эндпоинты: auth (token/refresh), users, documents (CRUD), chat (sync + SSE stream), health, metrics. Все защищены Bearer-токеном.*

### Метрики API в Grafana (Prometheus)
![Grafana API Metrics](docs/screenshots/grafana-api-metrics.png)

*За 24 часа: 10 загрузок документов, 5 RAG-запросов. Среднее время `/chat` — ~5.7 с (LLM-генерация через внешний API + векторный поиск).*

### Системные ресурсы (Node Exporter)
![System Metrics](docs/screenshots/grafana-system.png)

*CPU 26%, RAM 76%, SWAP 31% — всё запущено на одной машине: API + Worker + PostgreSQL + Qdrant + Redis + RabbitMQ + Grafana-стек.*

### Qdrant — точка данных с гибридными векторами
![Qdrant Point](docs/screenshots/qdrant-point.png)

*Иерархический чанкинг в действии: child-чанк с `parent_id`, dense-вектор (384 dim) + sparse-вектор (88 ненулевых компонент) для гибридного поиска.*

### RabbitMQ — фоновая обработка документов
![RabbitMQ](docs/screenshots/rabbitmq.png)

*10 задач индексирования поставлено в очередь → все обработаны Celery-воркером (0 оставшихся). Publish и Deliver auto-ack идут синхронно: 0.6 msg/s.*

### Мониторинг логов и ошибок (Loki)
![Grafana Logs](docs/screenshots/grafana-logs.png)

*Centralized logging всех контейнеров через Promtail → Loki. Видны всплески stderr в `rag_api`, LogQL-поиск по контейнерам в реальном времени.*

---

## 🏗 Архитектура

```mermaid
graph TD
    Client[Клиент] -->|Загрузка документа| API[FastAPI]
    API -->|Метаданные| DB[(PostgreSQL)]
    API -->|Задача| MQ[RabbitMQ]
    MQ --> Worker[Celery Worker]
    Worker -->|Эмбеддинги ONNX| Qdrant[(Qdrant)]

    Client -->|RAG-запрос| API
    API -->|Hybrid Search + RRF| Qdrant
    Qdrant -->|Top-K чанков| API
    API -->|SSE Stream| LLM[LLM: OpenRouter / Ollama]
    LLM --> Client

    subgraph Observability
        Promtail -->|Логи| Loki[(Loki)]
        API -.->|/metrics| Prometheus[(Prometheus)]
        Loki & Prometheus --> Grafana
    end
```

---

## ⚡ Ключевые технические решения

**Гибридный поиск с опциональным cross-encoder реранкингом**
Dense (`paraphrase-multilingual-MiniLM-L12-v2`, 384 dim) + Sparse (BM25, sparse dim) объединяются через RRF, затем кандидаты дополнительно ранжируются по совпадениям с терминами запроса. Cross-encoder включён по умолчанию через `RERANKER_ENABLED=true`, поскольку приоритет — качество поиска.

Реранкинг добавляет задержку и требует около 1 GB памяти под модель. Если для
конкретного deployment важнее latency/ресурсы, его можно выключить:

```env
RERANKER_ENABLED=false
```

В установленном `fastembed 0.8.0` `TextCrossEncoder.list_supported_models()` возвращает:

| Модель | Лицензия | Размер | Язык/решение |
| :--- | :--- | ---: | :--- |
| `Xenova/ms-marco-MiniLM-L-6-v2` | Apache-2.0 | 0.08 GB | English, не подходит как русский default |
| `Xenova/ms-marco-MiniLM-L-12-v2` | Apache-2.0 | 0.12 GB | English, не подходит как русский default |
| `BAAI/bge-reranker-base` | MIT | 1.04 GB | выбранный коммерчески допустимый вариант; качество русского проверяется dev-замером |
| `jinaai/jina-reranker-v1-tiny-en` | Apache-2.0 | 0.13 GB | English |
| `jinaai/jina-reranker-v1-turbo-en` | Apache-2.0 | 0.15 GB | English |
| `jinaai/jina-reranker-v2-base-multilingual` | CC-BY-NC-4.0 | 1.11 GB | multilingual, но non-commercial; не выбран для корпоративного default |

`RETRIEVAL_TOP_K` — размер пула кандидатов после Qdrant/RRF, а единственный параметр
результата cross-encoder — `RERANK_TOP_K` (сколько вернуть после reranking).
Реранкер загружается лениво один раз, а CPU-инференс выполняется вне event loop.

**Оптимизация памяти: ×20**
`fastembed` (ONNX-инференс) вместо `transformers` + PyTorch — ~150 МБ против ~3 ГБ. Критично для деплоя на ограниченных ресурсах.

**Иерархический чанкинг**
Parent chunks (~1500 токенов) делятся на child chunks (~400 токенов). Поиск и контекст LLM используют найденные child-чанки: это сохраняет точный релевантный фрагмент и не заполняет prompt длинным или повторяющимся parent-текстом. `parent_text` остаётся в payload, но сейчас в контекст генерации не включается.

**Архитектурная изоляция тенантов**
Каждый запрос к Qdrant и PostgreSQL жёстко фильтруется по `tenant_id`. Утечка между клиентами невозможна по конструкции — подтверждено интеграционными тестами.

**Автогенерация секретов**
RSA-ключи для JWT (RS256) генерируются при первом запуске через `entrypoint.sh`. Никаких секретов в git, никаких ручных шагов.

**Настоящий SSE-стриминг**
Фоновый поток читает LLM-ответ токен за токеном, кладёт в `queue.Queue`. Async-код читает очередь через `asyncio.to_thread(queue.get)` — event loop не блокируется.

---

### Чат с агентом LangGraph

В [Swagger](http://localhost:8000/docs) авторизуйтесь и передайте вопрос в параметре `query`.

| Режим | POST | POST с потоком SSE |
|---|---|---|
| Обычный RAG | `/api/v1/chat` | `/api/v1/chat/stream` |
| Агент LangGraph | `/api/v1/agent/chat` | `/api/v1/agent/chat/stream` |

```bash
curl -X POST -G http://localhost:8000/api/v1/agent/chat \
  -H "Authorization: Bearer $TOKEN" \
  --data-urlencode "query=Что возвращает LEFT JOIN при отсутствии совпадения?"
```

Агент проверяет контекст и при нехватке данных один раз переформулирует
запрос. Через агента можно посмотреть
список документов и запросить удаление. Подтвердить его может только
инициатор в течение пяти минут через `POST /api/v1/agent/confirm`.

#### Обычный RAG и агент на dev

| Метрика | Обычный RAG | Агент |
|---|---:|---:|
| Верные ответы и обоснованные отказы | 38/42 | 40/42 |
| Ложные отказы | 4 | 2 |
| Среднее время ответа | 31,9 с | 58,7 с |

Оба режима использовали `claude-sonnet-5-5` через Shupp. В этом прогоне
допускалось два повтора. Все три улучшения произошли после первого,
поэтому лимит снизили до одного. Новый лимит ещё не замеряли.
[Методика и результаты по вопросам](docs/agent-benchmark.md).

## 🛠 Стек

| Категория | Технологии |
| :--- | :--- |
| **Backend** | Python 3.12, FastAPI, Pydantic v2, SQLAlchemy 2.0 async |
| **AI / RAG** | FastEmbed ONNX, Hybrid Search (Dense + Sparse), RRF Fusion |
| **LLM** | OpenRouter, Groq, Ollama, vLLM (OpenAI-compatible) |
| **Очереди / Кэш** | Celery, RabbitMQ, Redis |
| **Хранилища** | PostgreSQL 18, Qdrant Vector DB |
| **Observability** | Prometheus, Grafana, Loki, Promtail, Node Exporter |
| **DevOps** | Docker, Docker Compose, Poetry, Alembic, GitHub Actions, pytest, testcontainers |

---

## ⚡ Быстрый старт

```bash
git clone https://github.com/ProgKenhy/Enterprise_Knowledge_Assistant.git
cd Enterprise_Knowledge_Assistant
cp .env.example .env
```

В `.env` укажите ключ Shupp в `OPENAI_API_KEY`.
При запросах к внешней модели ей передаются вопрос и фрагменты документов.

```bash
docker compose up -d --build
```

Файлы документов хранятся в общем постоянном Docker volume `uploads_data`,
который используют API и worker.

**Автоматически при старте:**
- ✅ RSA-ключи JWT сгенерированы (`entrypoint.sh`)
- ✅ Миграции Alembic применены
- ✅ Запущены: API, Worker, PostgreSQL, Qdrant, Redis, RabbitMQ, Prometheus, Grafana, Loki

*~2 минуты при первом запуске — скачивание ONNX-моделей*

### Память при локальном запуске

По умолчанию Celery обрабатывает один документ за раз (`INDEXING_CONCURRENCY=1`).
FastEmbed рассчитывает плотные векторы пакетами по 16 фрагментов
(`EMBEDDING_BATCH_SIZE=16`). При пиках памяти попробуйте 8. Меньшие пакеты
и последовательная обработка могут увеличить время индексации.

Для worker и Qdrant заданы отдельные лимиты по 3 ГиБ (`WORKER_MEM_LIMIT=3g`
и `QDRANT_MEM_LIMIT=3g`). При превышении лимита возможна остановка процесса
из-за нехватки памяти. Остальные сервисы в эти 6 ГиБ не входят.
Чтобы изменить параметры, задайте их в `.env` и после завершения индексации
выполните `docker compose up -d --no-deps worker qdrant`.
Во время индексации следите за расходом через `docker stats rag_worker rag_qdrant`.
Сумма RSS дочерних процессов повторно учитывает общие страницы.

**Локальный LLM без API-ключа (Ollama):**
```env
LLM_PROVIDER=ollama
LLM_MODEL=qwen2.5:7b
OPENAI_API_KEY=
OPENAI_BASE_URL=http://host.docker.internal:11434/v1
```

**Интерфейсы:**

| Сервис | URL | Доступ |
| :--- | :--- | :--- |
| API (Swagger) | http://localhost:8000/docs | — |
| Grafana | http://localhost:3000 | admin / admin |
| RabbitMQ | http://localhost:15672 | guest / guest |
| Qdrant | http://localhost:6333/dashboard | — |
| Prometheus | http://localhost:9090 | — |

---

## 📊 Observability

Импорт дашбордов: **Grafana → Dashboards → Import**

| Дашборд | ID | Источник данных |
| :--- | :--- | :--- |
| FastAPI Observability | `22676` | Prometheus |
| Node Exporter Full | `1860` | Prometheus |
| System Errors | кастомный | Loki |

LogQL для мониторинга ошибок:
```logql
{container="rag_api"} |= "ERROR"
count_over_time({stream="stderr"} [1m])
{container="rag_api"} |= "SyntaxError"
```

Эндпоинты метрик: `/metrics` (FastAPI), `:9100/metrics` (Node Exporter), `:3100` (Loki API).

### Отслеживание индексации документа

Запрос `GET /api/v1/documents/{document_id}` и список документов возвращают
`indexing_progress`: этап (`queued`, `starting`, `loading`, `splitting`, `embedding`,
`storing`, `retry_wait`, `completed` или `failed`), процент, номер попытки и текст
последней ошибки. Поле `status` показывает общий статус; во время ожидания повтора
он будет `pending`, а этап — `retry_wait`.

Чтобы повторно запустить завершившийся ошибкой документ, войдите под `admin` или
`superadmin` и вызовите `POST /api/v1/documents/{document_id}/reindex`.
Повторная загрузка файла не нужна: API использует сохранённый оригинал.
Endpoint принимает только документы со статусом `failed`; если оригинальный файл
отсутствует, он вернёт `409 Conflict`. После принятия запроса документ снова будет
`pending`, а новая ошибка или ход обработки появятся в `indexing_progress`.

Для полного traceback задачи смотрите логи worker:

```bash
docker compose logs -f worker
```

---

## 🧪 Тесты

```bash
poetry install
poetry run pytest -v
```

**Ключевые сценарии:**
- `test_chat_endpoint_strict_tenant_isolation` — данные тенанта A не видны тенанту B
- `test_chat_stream_endpoint_sse_format` — корректный SSE-формат стриминга
- `test_cannot_get_other_tenants_document` — 404 вместо 403 (не раскрываем факт существования)
- `test_duplicate_file_rejected` — дедупликация по SHA-256

Внешние зависимости (Qdrant, LLM, Celery) изолированы через `app.dependency_overrides` и `testcontainers`.

### Оценка retrieval

Ниже — сравнение dense, sparse и hybrid retrieval на dev-наборе из 35 вопросов
с ответом. Это benchmark поиска, а не шаг настройки приложения: для обычного
запуска не нужно создавать evaluation-тенант или запускать эти проверки.
Релевантным считался чанк, в котором совпадал документ и нормализованный
фрагмент ответа присутствовал в тексте чанка или его родительском тексте.
Документные Hit@k показывают, был ли найден нужный документ, даже если точный
фрагмент не попал в чанк. Значения относятся к локальному корпусу и могут
отличаться на документах другого проекта.

#### Запустить оценку на своём корпусе

Поместите документы в `eval/corpus/` и заполните параметры `EVAL_*`
по образцу [.env.example](.env.example). Подробнее в [инструкции](eval/README.md).

Для генерации вопросов текст корпуса отправляется на указанный LLM endpoint.
Используй одобренный провайдер или локальный endpoint.

Сначала отдельно сгенерируй кандидаты:

```bash
poetry run python -m eval.dataset.generate_candidates --count 60
```

Кандидаты сохраняются в `eval/data/candidates.jsonl`. При ошибке запускай ту же
команду повторно: уже записанные кандидаты сохраняются, а обработанные чанки
пропускаются. Не меняй `--count` и `--seed` при возобновлении. Перед оценкой
просмотри вопросы и evidence в этом файле; генерация может дать неудачный
вопрос, а некоторые запросы к LLM могут быть отклонены.

Когда кандидаты готовы, собери dataset и выполни оценку:

```bash
make eval-retrieval
```

Этот шаг **не вызывает LLM для генерации кандидатов**. Он читает сохранённый
`eval/data/candidates.jsonl`, создаёт `eval/data/dataset.jsonl` (split 80% `dev` / 20%
`test`), проверяет evidence, загружает документы в тестовый tenant, ждёт
индексации, запускает dense/sparse/hybrid и печатает таблицу. Каждый кандидат
становится answerable-вопросом; dataset перезаписывается при каждом запуске.
Результаты по вопросам и агрегаты сохраняются в
`eval/results/retrieval/dev/<mode>.json`, сводка — в
`eval/results/retrieval/dev/summary.json`. Mapping документов хранится локально в
`eval/data/document_ids.json`; вручную tenant ID и mapping задавать не нужно.
Оркестратор называется `eval.retrieval.benchmark`: он строит dataset,
валидирует и загружает corpus, затем запускает все три режима retrieval.

| Режим | Hit@5 | Hit@10 | MRR | n | Doc Hit@5 | Doc Hit@10 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| dense | 0.6857 | 0.8286 | 0.6256 | 35 | 0.8000 | 0.8286 |
| sparse | 0.7143 | 0.7143 | 0.5833 | 35 | 0.7714 | 0.8000 |
| hybrid | 0.8571 | 0.8857 | 0.7140 | 35 | 0.9143 | 0.9143 |

Контрольная точка B требует повторить этот же прогон с `--rerank` и сравнить
результаты. Команды для двух режимов:

```bash
poetry run python -m eval.retrieval.run --tenant-id "$EVAL_TENANT_ID" \
  --dataset eval/data/dataset.jsonl --document-ids eval/data/document_ids.json \
  --mode hybrid --split dev --output eval/results/retrieval/dev/hybrid_no_rerank.json
poetry run python -m eval.retrieval.run --tenant-id "$EVAL_TENANT_ID" \
  --dataset eval/data/dataset.jsonl --document-ids eval/data/document_ids.json \
  --mode hybrid --split dev --rerank --output eval/results/retrieval/dev/hybrid_rerank.json
```

| Режим | Hit@5 | MRR | Faithfulness | Correct | Статус |
| :--- | ---: | ---: | ---: | ---: | :--- |
| hybrid без cross-encoder | 0.8571 | 0.7140 | 0.9048 | 1.8095 | dev, n=35/42 |
| hybrid с cross-encoder | 0.8857 | 0.7833 | — | — | dev retrieval, n=35 |

Прирост reranker на retrieval dev: `+0.0286` Hit@5 и `+0.0693` MRR;
Doc Hit@5 остался `0.9143`. Faithfulness и Correct для reranker ещё не
перегенерировались через LLM judge, поэтому оставлены `—`, а не перенесены
из baseline.

Единичный контрольный прогон `test` без cross-encoder: `n=15`, Hit@5 `0.8667`,
MRR `0.7500`, Doc Hit@5 `0.9333`. Результат сохранён в
`eval/results/retrieval/test/hybrid.json`.

Задержка именно шага cross-encoder измерена после одного cold-start вызова и 30
прогретых повторов на 10 кандидатах (`BAAI/bge-reranker-base`, batch size по
умолчанию FastEmbed):

| Железо/ОС | Cold start | Warm p50 | Warm p95 |
| :--- | ---: | ---: | ---: |
| AMD Ryzen 5 5500U, 12 vCPU, 14 GiB RAM, Linux 7.3.8 | 6722 ms | 195.63 ms | 282.43 ms |

Cold start в p95 не включён. Для Faithfulness/Correct с реранкером нужен отдельный
LLM answer/judge-прогон; текущая таблица честно показывает только измеренные
retrieval-метрики.

#### Оценка ответов

Ответы поколения зафиксированы как версия промпта `answer_v1`. В системном
промпте генератора точный отказ задан фразой «В документах нет ответа»:

```text
Если в контексте нет ответа на вопрос, ответь ровно: "В документах нет ответа".
```

Для создания ответов на dev-наборе используется:

```bash
poetry run python -m eval.answers.generate \
  --tenant-id <tenant_id> \
  --split dev \
  --mode hybrid
```

Скрипт сохраняет вопрос, эталон, реальный контекст после
`prepare_generation_context`, идентификаторы retrieved-чankов и ответ. Затем
отдельный вызов судьи с температурой `0` оценивает контекст, ответ и эталон:

```bash
poetry run python -m eval.answers.judge
```

Ответы сохраняются в `eval/results/answers/answer_v1/dev.jsonl`, вердикты — в
`eval/results/answers/answer_v1/judged_dev.jsonl`.

Фактический dev-прогон использовал:

- answer-модель: `google/gemma-3-27b-it`;
- retrieval mode: `hybrid`;
- модель судьи: `openai/gpt-4o-mini`;
- температура судьи: `0`;
- набор: 42 вопроса (`35` answerable, `7` unanswerable).

| Метрика | Значение |
| :--- | ---: |
| Faithfulness | 0.9048 |
| Средний correct | 1.8095 |
| Корректные отказы | 1.0000 |
| Ложные отказы | 0.1714 |

Вердикты сохранены в `eval/results/answers/answer_v1/judged_dev.jsonl`. Изучены
руками 10 спорных случаев из `eval/results/answers/answer_v1/manual_review.jsonl`.
Точные совпадения ручной оценки и судьи по `(faithful, correct)` — 4 из 10;
остальные случаи расходились, в основном в Faithfulness отказа и смысле
частичного ответа. Поэтому значения судьи следует считать вспомогательной
метрикой, а не истиной.

#### Эксперименты с чанками

Параметры splitter задаются аргументами `IndexingPipeline`/`HierarchicalSplitter`,
не env-переменными. Базовый вариант: parent `1500`, child `400`, overlap `50`
токенов (`cl100k_base`). Для dev запусти:

```bash
make eval-chunks
```

Команда индексирует корпус в отдельные уникальные Qdrant-коллекции для child
`400`, `200` и `600`; коллекции не очищаются и не переиспользуются. Для каждого
размера создаются retrieval-результаты и два answer-прогона: с child-контекстом
и с parent-контекстом. JSON содержит Hit@5, MRR, число индексированных child
чанков, длительность индексации, среднее число токенов контекста, Faithfulness
и средний `correct`. Артефакты каждого запуска складываются в отдельную папку
`eval/results/chunking/<split>/<run-id>/`.

Сначала выбери конфигурацию по dev: сравни Hit@5/MRR между child-размерами и
Faithfulness/`correct` между вариантами parent-context. Затем ровно один раз
проведи контрольный прогон baseline и выбранного размера на test, например:

```bash
make eval-chunks-test TEST_CHILD_SIZES=400,200
```

Здесь `400` — baseline, `200` — выбранный по dev размер. Для выбора другого
варианта укажи, например, `TEST_CHILD_SIZES=400,600`. Parent-context не меняет
векторы, поэтому для него используется та же коллекция данного child-размера.
Каждый новый запуск индексации получает новые имена коллекций, чтобы не удалять
результаты предыдущих прогонов.

#### Результаты эксперимента

На текущем корпусе лучший dev-вариант — child `200` с контекстом из найденных
child-чанков: он дал максимальные Hit@5/MRR и лучший `correct` среди вариантов.
Hit@k/MRR посчитаны на 35 answerable-вопросах; answer-метрики — на всех 42.

| Child | Контекст | Child-чанки | Индексация, с | Hit@5 | MRR | Контекст, токенов | Faithfulness | Correct, ср. |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 200 | child | 3759 | 162.6 | 0.8857 | 0.8076 | 1939.7 | 0.9524 | 1.9048 |
| 200 | parent | 3759 | 162.6 | 0.8857 | 0.8076 | 1924.7 | 0.9048 | 1.8095 |
| 400 | child | 1796 | 80.5 | 0.8571 | 0.7226 | 1931.6 | 0.9048 | 1.8095 |
| 400 | parent | 1796 | 80.5 | 0.8571 | 0.7226 | 1970.6 | 0.8571 | 1.7381 |
| 600 | child | 1208 | 56.7 | 0.8286 | 0.7167 | 1946.9 | 0.9524 | 1.8571 |
| 600 | parent | 1208 | 56.7 | 0.8286 | 0.7167 | 1911.8 | 0.8333 | 1.6667 |

Все dev-ответы сгенерированы `google/gemma-3-27b-it` и оценены судьёй
`openai/gpt-4o-mini` при температуре 0. На test baseline использовал эти же
модели; для child `200` из-за лимита OpenRouter использовались
`meta/muse-ember-1.1:free` и судья `nvidia/nemotron-3-ultra-550b-a55b:free`.
Поэтому Faithfulness/Correct test-вариантов напрямую не сравниваются.
Retrieval сравним. Test результаты:

| Child | Child-чанки | Индексация, с | Hit@5 | MRR | Контекст, токенов | Faithfulness | Correct, ср. |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 400 baseline | 1796 | 78.5 | 0.8667 | 0.7500 | 1908.1 | 0.9444 | 1.8889 |
| 200 выбранный | 3759 | 160.6 | 0.8667 | 0.7789 | 1921.0 | 1.0000 | 1.8889 |

Test-артефакты сгруппированы по запуску в `eval/results/chunking/test/`.
Все per-query записи и модели указаны в этих файлах.

Если test-прогон прервался после baseline и нужно выполнить только выбранный
вариант, не запускай повторно весь test-набор. Например, для выбранного child
`200` с child-контекстом выполни:

```bash
python -m eval.chunking.experiments --split test --child-sizes 200 --parent-context off
```

Для повторяемого сравнения ответов baseline и выбранного варианта используй
одинаковые answer- и judge-модели для обоих прогонов.

---

## 🔄 CI/CD

GitHub Actions на каждый push в `main` / `develop`:

1. **Lint** — Ruff linter + formatter check
2. **Test** — pytest с реальными сервисами (PostgreSQL, Redis, RabbitMQ, Qdrant в контейнерах)
3. **JWT** — автогенерация RSA-ключей перед тестами

---

## 📂 Структура

```
.
├── src/eka/
│   ├── api/v1/endpoints/     # HTTP-маршруты
│   ├── core/
│   │   ├── indexing/         # Загрузчики (PDF/DOCX/HTML/MD), сплиттер, эмбеддинги
│   │   └── rag/              # HybridRetriever + RRF, Generator (SSE)
│   ├── db/                   # SQLAlchemy модели
│   ├── tasks/                # Celery-задачи индексирования
│   └── deps.py               # DI, аутентификация
├── eval/                     # Датасеты и pipeline оценки RAG
│   ├── data/                 # Candidates, dataset, document ID mapping
│   ├── dataset/              # Подготовка вопросов, проверка и загрузка
│   ├── retrieval/            # Dense/sparse/hybrid benchmark
│   ├── answers/              # Генерация ответов и judge
│   ├── chunking/             # Эксперименты с чанками
│   └── results/              # Результаты по типу эксперимента и run ID
├── tests/                    # Unit + Integration
├── monitoring/               # Prometheus, Loki, Promtail конфиги
├── keys/generate_rsa_keys.py
├── entrypoint.sh             # Автогенерация ключей + миграции
├── docker-compose.yml
├── Dockerfile                # Multi-stage build
└── pyproject.toml
```

---

## 🔮 Roadmap

- [x] Гибридный поиск (Dense + Sparse + RRF)
- [x] Иерархический чанкинг (parent/child)
- [x] Полный observability-стек (Prometheus + Grafana + Loki)
- [x] Автогенерация JWT-ключей, zero-config деплой
- [x] CI/CD с GitHub Actions
- [ ] RAGAS — автоматическая оценка качества Retrieval и Generation
- [ ] OpenTelemetry distributed tracing
- [ ] Keycloak SSO (OAuth2/OIDC)

---

## 👤 Автор

**[@ProgKenhy](https://github.com/ProgKenhy)** — открыт к обсуждению архитектурных решений и предложениям о сотрудничестве.

📧 sashok20053@gmail.com

---

*Если проект оказался полезным — поставь ⭐*
