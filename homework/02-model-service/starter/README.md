# ДЗ-2. Сервис описания изображений

Шибаев Александр, М05-611.

Сервис принимает JPEG или PNG и возвращает подпись на английском.
HTTP и gRPC используют готовый `ModelRunner` и запускаются из одного образа.
Модель загружается один раз при старте каждого процесса.

## Подготовка и тесты

Нужен запущенный Docker. Команды выполняются из корня репозитория:

```bash
cd homework/02-model-service/starter
bash run_tools.sh python download_model.py
bash run_tools.sh pytest -q tests/test_given.py
bash run_tools.sh python -m grpc_tools.protoc -Iproto \
  --python_out=. --grpc_python_out=. proto/predict.proto
bash run_tools.sh pytest -q
```

Скачиваются веса SmolVLM-256M-Instruct из зафиксированной в манифесте ревизии.
Скрипт сверяет SHA-256 файлов. Веса занимают около 518 МБ и не входят в Git.
Python-классы Protobuf генерируются локально для тестов, а для сервиса — при сборке образа.

## Запуск

Дальнейшие команды также выполняются из `starter/`. Имена `hw2-http`,
`hw2-grpc` и порты 8000, 50051 должны быть свободны.
Сеть `hw2-network` создаётся скриптом `run_tools.sh`.

```bash
docker build -t hw2:model .
docker volume create hw2-logs

docker run -d --name hw2-http --network hw2-network -p 127.0.0.1:8000:8000 \
  --mount type=bind,source="$PWD/../assets",target=/models,readonly \
  --mount type=volume,source=hw2-logs,target=/logs \
  hw2:model http

docker run -d --name hw2-grpc --network hw2-network -p 127.0.0.1:50051:50051 \
  --mount type=bind,source="$PWD/../assets",target=/models,readonly \
  --mount type=volume,source=hw2-logs,target=/logs \
  hw2:model grpc

curl http://127.0.0.1:8000/health
docker logs hw2-grpc
```

Нужно дождаться `ready: true` в HTTP и `gRPC ready` в журнале gRPC.
Оба контейнера читают одни веса из bind mount. Флаг `readonly` запрещает
случайную запись в модель. Журнал находится в общем Docker volume и
сохраняется при удалении контейнеров. `HF_HUB_OFFLINE` и `TRANSFORMERS_OFFLINE`
запрещают подкачивать модель при запуске сервиса.

## Проверка ответов и хранения

```bash
bash run_tools.sh python check.py \
  --http http://hw2-http:8000 --grpc hw2-grpc:50051 --report state/responses.json

docker exec hw2-http python -c \
  'from pathlib import Path; Path("/models/write-probe").write_text("x")'

docker exec hw2-http cat /logs/requests.jsonl
```

Клиент сравнивает четыре запроса в Python, HTTP и gRPC: подпись, версию
модели и хеш исходного файла. Сетевые вызовы должны иметь разные `request_id`.
Проверяются также шесть неверных входов и некорректный base64 в HTTP.
Попытка записи должна завершиться ошибкой `Read-only file system`.

Для проверки сохранности выберите `request_id` ответа gRPC из
`state/responses.json` и найдите его в журнале HTTP-контейнера.
Затем замените контейнеры, сохранив том:

```bash
docker rm -f hw2-http hw2-grpc

docker run -d --name hw2-http --network hw2-network -p 127.0.0.1:8000:8000 \
  --mount type=bind,source="$PWD/../assets",target=/models,readonly \
  --mount type=volume,source=hw2-logs,target=/logs \
  hw2:model http

docker exec hw2-http cat /logs/requests.jsonl
docker rm -f hw2-http

empty_dir=$(mktemp -d)
docker run --rm --mount type=bind,source="$empty_dir",target=/models,readonly hw2:model http
```

В журнале должна остаться запись с тем же ID. Последняя команда должна
завершиться с ошибкой `Model files missing`.

## Контракт

В HTTP изображение передаётся строкой `image_base64` в JSON. Обработчик
декодирует её с `validate=True` и передаёт исходные байты в `CaptionInput`.
gRPC принимает файл непосредственно в поле `bytes image`.

Общий валидатор допускает JPEG и PNG размером до 1 048 576 байт и
1 048 576 пикселей. `max_new_tokens` принимает значения от 1 до 48.
Пропущенный лимит передаётся как `None`, и модель выбирает 24.
Ноль недопустим. В Protobuf поля запроса объявлены `optional`, поэтому
`HasField` позволяет отличить отсутствие лимита от явно переданного нуля.

Неверный ввод даёт HTTP 422 или gRPC `INVALID_ARGUMENT`. В ответе четыре
поля: `caption`, `model_version`, `request_id`, `image_sha256`.

## Свои тесты

В `tests/test_student.py` добавлены два случая:

- `test_image_at_pixel_limit`: PNG 1024 × 1024 должен приниматься. Ловит
  ошибку на границе, если отклонять число пикселей `>= MAX_PIXELS` вместо `> MAX_PIXELS`.
- `test_gif_is_rejected`: небольшой корректный GIF должен отклоняться.
  Ловит отсутствие проверки формата: одного успешного декодирования в Pillow недостаточно.

Этих случаев нет в выданных тестах и `check.py`.

## Результаты

Проверено 2 декабря 2026 года на macOS arm64, Docker Desktop 28.5.1.
Сервисы работали в Linux aarch64 с Python 3.13.12 и CPU-версией PyTorch 2.10.0.
Версии пакетов и ID образа — в [environment.json](../results/environment.json).

| Проверка | Результат |
|---|---|
| [Тесты готовой части](../results/pytest-given.txt) | `9 passed in 11.06s` |
| [Все тесты](../results/pytest.txt) | `28 passed, 1 warning in 9.61s` |
| [Зависимости образа](../results/pip-check.txt) | `No broken requirements found.` |
| [HTTP health](../results/health.json) | `ready: true` |
| [Запуск gRPC](../results/grpc-ready.txt) | `gRPC ready` |
| [Клиент проверки](../results/check.txt) | Совпали все четыре ответа, неверные входы отклонены |
| [Запись в модель](../results/read-only.txt) | `OSError: [Errno 30] Read-only file system` |
| [Запуск без модели](../results/missing-model.txt) | `FileNotFoundError: Model files missing in /models` |

Предупреждение pytest относится к использованию httpx в TestClient из
выданных зависимостей FastAPI/Starlette; ошибок тестов нет.

Вывод клиента:

```text
cats-default: In this image we can see two cats on the couch.
bee-24: In this image there are flowers and plants.
candy-24: In this image we can see a hand with some objects on it.
cats-one-token: In
OK: 4 captions × Python/HTTP/gRPC; 6 shared invalid inputs + invalid HTTP base64
```

Все сетевые ответы сохранены в [responses.json](../results/responses.json).
Запись gRPC с ID `5dda6f7bf5064f11aa5c1d6f316a10c1` прочитана из
HTTP-контейнера [до удаления](../results/log-before.jsonl) и
[после замены контейнеров](../results/log-after.jsonl). Обе записи совпали
целиком, включая время, подпись и хеш изображения.

Тестовые контейнеры после проверки удалены. Образ, веса и том `hw2-logs`
оставлены локально для повторного запуска.

## Использованные материалы

[Условие задания](../README.md), выданные `model.py`, `check.py` и тесты.
При подготовке реализации использовался ИИ. Проверки выполнялись локально
в Docker с настоящей моделью; их вывод приложен в `results/`.
