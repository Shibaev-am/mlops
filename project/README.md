# Где я видел этот график?

Поиск статьи по скриншоту научного графика: изображение → DINOv2 → запрос к Triton →
пять графиков из SciCap со ссылками на arXiv. Исследуем, при каком сжатии, уменьшении
и обрезке поиск перестаёт узнавать источник, и сравниваем его с 64-битным pHash.

Это реализация [итогового проекта курса](https://github.com/ekolodin/mlops/blob/main/project/README.md).
Полный прогон завершён: **100 000 графиков, 900 искажённых запросов и 20 областей из PDF**.
DINO Hit@5: **80,89% / 90%**, pHash: **71,33% / 5%** соответственно.
При уменьшении до 64 px pHash лучше: **100% против 47%**.
[Отчёт, ошибки и приёмка](VALIDATION.md) · [Сырые результаты](reports/full/).

## Запуск с готовым индексом

[Архив и контрольные суммы — GitHub Release](https://github.com/Shibaev-am/mlops/releases/tag/plotfinder-2026-12-02).
Архив 3 268 893 227 байт разделён на четыре части из-за ограничения размера одного
файла Release. [Манифест частей](reports/full/release-manifest.json).
SHA-256 собранного архива:
`8dac83d23b1c624da8aa497b3b460e7add69386af91baae54fbcf420d56dac21`.
В нём уже есть 100 000 исходных изображений, каталог, эмбеддинги, FAISS, pHash,
фиксированные запросы и результаты. Код берётся из этого репозитория.

На Linux x86_64 с Docker Compose и Python 3.11:

```bash
git clone --branch codex/plotfinder https://github.com/Shibaev-am/mlops.git
cd mlops/project
python3.11 -m pip install uv==0.6.5
uv sync --frozen
mkdir -p dist
release_url=https://github.com/Shibaev-am/mlops/releases/download/plotfinder-2026-12-02
for part in 00 01 02 03; do
  curl --fail --location --retry 3 --continue-at - \
    "$release_url/plotfinder-data.tar.gz.part$part" \
    --output "dist/plotfinder-data.tar.gz.part$part"
done
cat dist/plotfinder-data.tar.gz.part00 dist/plotfinder-data.tar.gz.part01 \
    dist/plotfinder-data.tar.gz.part02 dist/plotfinder-data.tar.gz.part03 \
    > dist/plotfinder-data.tar.gz
echo '8dac83d23b1c624da8aa497b3b460e7add69386af91baae54fbcf420d56dac21  dist/plotfinder-data.tar.gz' | sha256sum --check
tar -xzf dist/plotfinder-data.tar.gz
export OMP_NUM_THREADS=8
bash scripts/accept.sh data/full 100000 runs/recheck
uv run --frozen plotfinder evaluate --catalog data/full/catalog.jsonl \
  --queries data/queries --split test --output runs/retest
uv run --frozen plotfinder evaluate --catalog data/full/catalog.jsonl \
  --queries data/manual --split manual --output runs/remanual
PLOTFINDER_CATALOG=data/full/catalog.jsonl uv run --frozen streamlit run app.py
```

При первом кодировании модель (~88 MB) скачивается с Hugging Face по закреплённой
ревизии. Для офлайн-работы заранее заполните HF-кэш. Имена `recheck`, `retest`, `remanual`
должны быть новыми: старые результаты не перезаписываются. Для готового архива достаточно
примерно 15 GB свободного места с учётом частей, объединённого архива, распаковки,
окружения и контейнера; для восстановления из исходного ZIP запас больше — см. ниже.

## Среда и первый запуск

Основная платформа сервера — Linux x86_64 с Docker Compose v2. Для клиента и подготовки
данных нужен Python 3.11. Зафиксированное окружение рассчитано на CPU и Mac MPS; по умолчанию CPU.
Модель не обучается. На Mac ARM клиент работает нативно, а запуск образа Triton через
эмуляцию `linux/amd64` — отдельная проверка совместимости, не замена приёмки на Linux x86_64.

На Linux lockfile выбирает CPU-сборку PyTorch, без ненужных CUDA-библиотек. Для Mac
рекомендуется `--device mps` и `OMP_NUM_THREADS=1`: совместная многопоточность FAISS и PyTorch
в проверенной комбинации wheels приводила к аварийному завершению CPU-клиента.
С одним OpenMP-потоком проверены и CPU, и MPS. Для `accept.sh` задайте `PLOTFINDER_DEVICE=mps`.

Все следующие команды выполняются из папки `project`:

```bash
python3.11 -m pip install uv==0.6.5
uv sync --frozen
uv run --frozen pytest -q
uv run --frozen ruff check .
```

Точные транзитивные зависимости и хеши пакетов находятся в `uv.lock`. Для сервера
по умолчанию используются официальные бинарники NVIDIA из `nvidia-pytriton==0.7.0`
(Triton 2.51.0), Python backend и FAISS CPU. PyTriton не заменяет сервер: контейнер запускает
сам `tritonserver` и обычный `model.py`. Базовый Python-образ закреплён по digest.
GPU серверу не нужен. HTTP-клиент 2.55.0 проверяется с этим сервером.

## Данные и индекс

Исходник — [SciCap 2021](https://github.com/tingyaohsu/SciCap): 133 543 одиночных графика
до нашей очистки, а также составные фигуры. Архив около 19,5 GB; потребуется дополнительное
место для распаковки, выбранных PNG и образа Docker. Рекомендуется не менее 80 GB свободного
места. Расход памяти и время полного расчёта измеряются на своей машине, начиная с 1 000 объектов.

```bash
uv run --frozen plotfinder fetch
uv run --frozen plotfinder extract
uv run --frozen plotfinder prepare --count 1000 --output data/pilot
uv run --frozen plotfinder embed --catalog data/pilot/catalog.jsonl --batch-size 32
uv run --frozen plotfinder index --catalog data/pilot/catalog.jsonl
uv run --frozen plotfinder phash --catalog data/pilot/catalog.jsonl
```

`fetch` сохраняет URL, размер и SHA-256 в `data/raw/scicap_data.source.json`. Для повторения
конкретного прогона передайте `fetch --sha256 <хеш из source.json>`. Загрузка через эту команду
возобновляется из `.zip.part`. Распаковка проверяет пути и CRC ZIP. При повторном извлечении
уже имеющиеся файлы пропускаются по размеру; для проверки изменённой распаковки используйте
новую папку. Все рабочие данные исключены из Git.

Проверенный исходный ZIP: **19 489 895 219 байт**, SHA-256
`6f12b9f1a6b545c036bfed6d7bf7e6ea812b1f0d44ed7fda62d44341e86e5455`.
Он закреплён в загрузчике по умолчанию. Диапазонный путь дополнительно проверяет
закреплённые SHA-256 центрального каталога и конца ZIP. Если сначала получен только
subset, `uv run --frozen python scripts/complete-source.py` догрузит пропущенные байты
и сохранит **полный** ZIP с проверкой этого SHA-256, используя уже скачанные диапазоны.

Если полный ZIP скачивается слишком медленно, доступен второй путь: диапазонные запросы
к **этому же архиву**, с проверкой исходных CRC каждого извлечённого файла:

```bash
# Быстрый пилот: 2 000 кандидатов; без большого снимка названий статей.
uv run --frozen plotfinder fetch-subset --candidates 2000 --workers 4
uv run --frozen plotfinder prepare --count 1000 --output data/pilot --allow-missing-titles

# Полные исходные одиночные изображения, подписи и метаданные (~5,3 GB диапазонов).
uv run --frozen plotfinder fetch-subset --candidates 0 --workers 4 --output data/raw/full-source
uv run --frozen plotfinder prepare --source data/raw/full-source --count 100000 --output data/full
```

Для пилота берутся первые записи изображений по позиции в ZIP — это отдельный, явно
зафиксированный способ отбора исходников. При `--candidates 0` загружаются все одиночные
графики. Если после очистки их недостаточно, используйте полный архив с составными фигурами.
Без метаданных пилот показывает arXiv ID вместо названия; для полного каталога этот режим
запрещён. Все ручные и итоговые метрики считаются на полном каталоге, не на пилотных ID.

Диапазонная загрузка хранит размер исходного ZIP, SHA-256 центрального каталога, хеши
диапазонов и правила отбора в `subset-source.json`. Это **не SHA-256 всего ZIP**.
`scicap-directory.zip` — разреженный внутренний кэш, а не пригодный для передачи архив.
Повторные запуски используют проверенные диапазоны, в том числе из незавершённого `.zip.part`.

`prepare` сначала сортирует одиночные изображения по `figure-ID`, удаляет точные дубли
декодированных RGB-пикселей и повреждённые записи, затем при нехватке добирает составные.
Порядок определяет стабильные INT64 ID. Исходные PNG копируются без пересжатия; RGB-пиксели
используются для удаления дублей и предобработки энкодера. Сохраняются метаданные, список отбракованных
файлов и статистика отбора. Новый каталог всегда строится в **новой папке**.
Оригинальные train/val/test объединены: в этом проекте это поисковый корпус без обучения.

Общий энкодер клиента и сборщика: `facebook/dinov2-small`, ревизия
`ed25f3a31f01632728cabb09d1542f84ab7b0056`. EXIF-ориентация, RGB с белым фоном для прозрачности,
белые поля до квадрата, bicubic 224×224 без center crop, ImageNet-нормализация,
CLS-вектор размерности 384, L2-нормализация. Предобработка записана в manifest индекса.

Эмбеддинги сохраняются партиями в memmap. Повторный `embed` продолжает прерванный расчёт,
если совпадают каталог, устройство, энкодер и параметры партии/процессов. `embedding-state.json`
содержит время расчёта и максимальный наблюдавшийся суммарный RSS основного процесса и его
дочерних процессов. После изменения параметров используйте новый каталог.
Для офлайн-расчёта на многопроцессорном CPU можно задать `embed --workers 4 --threads-per-worker 8`.
Каждый процесс использует тот же энкодер; партии записываются в исходном порядке, ID не меняются.
По умолчанию работает один процесс. Эти процессы не относятся к единственному instance Triton.

FAISS: `IndexIDMap2(IndexFlatIP(384))`, точный косинусный поиск на CPU.
Векторная часть 100 000 × 384 × 4 занимает 153 600 000 байт; это не весь RSS сервиса.
Хеши каталога, эмбеддингов и индекса позволяют обнаружить случайную подмену артефактов.

## Сервер, клиент и интерфейс

```bash
docker compose up --build -d --wait
uv run --frozen plotfinder search data/pilot/images/000000.png
PLOTFINDER_CATALOG=data/pilot/catalog.jsonl uv run --frozen streamlit run app.py
```

В `model_repository` находится ровно одна модель: `plot_search`. Её контракт:

| Вход | Выход |
|---|---|
| `EMBEDDING`, FP32, `[384]`, конечный единичный вектор | `NEIGHBOR_IDS`, INT64, `[5]`, в порядке близости |

`max_batch_size: 0`, один CPU instance. Индекс читается только в `initialize`.
Неверная размерность отклоняется сервером, остальные проверки вектора выполняет backend.
Сервер не содержит энкодер, не скачивает данные и не пересчитывает эмбеддинги при старте.
Порт 8000 опубликован только на loopback. Для удалённой машины используйте SSH-туннель;
клиент принимает `--url HOST:PORT`, Streamlit — переменную `TRITON_URL`.
Другой локальный порт задаётся через `TRITON_HTTP_PORT`; он остаётся привязан к loopback.

Альтернативный вариант через NGC (Triton 25.02, если реестр доступен):

```bash
docker compose -f compose.yaml -f compose.ngc.yaml up --build -d --wait
```

Чтобы закрепить NGC-образ после первого успешного получения:

```bash
docker image inspect nvcr.io/nvidia/tritonserver:25.02-py3 --format '{{json .RepoDigests}}'
```

Сохраните полученный `nvcr.io/nvidia/tritonserver@sha256:...` и передайте его через
`TRITON_IMAGE` при повторных сборках NGC-варианта. Стандартный CPU-путь NGC не использует.

## Полный каталог и обязательные проверки

```bash
uv run --frozen plotfinder prepare --count 100000 --output data/full
uv run --frozen plotfinder embed --catalog data/full/catalog.jsonl --batch-size 32
uv run --frozen plotfinder index --catalog data/full/catalog.jsonl
uv run --frozen plotfinder phash --catalog data/full/catalog.jsonl
bash scripts/accept.sh data/full 100000 runs/accept-full
```

Скрипт запускает сервер, заново кодирует 20 исходных изображений, проверяет первый ID,
все пять ID и равенство с локальным FAISS. Проверяет ошибку для размерности 383 и следующий
корректный запрос. Перезапускает Triton и повторяет проверки; сравнивает ID и хеш индекса.
Сохраняет результаты, логи, версии, Dockerfile с digest базового образа, состояние Git и расход ресурсов.
Примеры с разницей двух лучших cosine scores ≤ 1e-6 пропускаются как неоднозначные;
их ID записываются отдельно. Если 20 однозначных примеров нет, проверка падает.
При сравнении локального и сетевого top-5 допускаются перестановки и замена на границе
пятёрки только в пределах 1e-6 по cosine score: разные SIMD/BLAS реализации могут отличаться
на один шаг FP32. Первый ID для self-retrieval всё равно обязан совпасть с исходным.
Для прототипа: `bash scripts/accept.sh data/pilot 1000 runs/accept-pilot`.

На Linux весь автоматический путь от загрузки до оценки запускается командой
`bash scripts/full-run.sh`. Этапы и логи сохраняются в `runs/full-build`.
Скрипт продолжает загрузку и расчёт эмбеддингов после прерывания; завершённые каталоги
и наборы запросов сохраняются. Для повторной приёмки и оценки нужны новые папки результатов.
Параметры машины: `DOWNLOAD_WORKERS` (по умолчанию 8), `BATCH_SIZE` (64),
`OMP_NUM_THREADS` и `OPENBLAS_NUM_THREADS` (8). Скриншоты из PDF собираются отдельно.
Для офлайн-энкодера отдельно задаются `ENCODER_WORKERS` (1) и `THREADS_PER_WORKER` (8).
Скорость сети стоит измерить заранее: в проверенном окружении пользовательский прокси
существенно замедлял публичный архив. Настройки сети скрипт самостоятельно не меняет.

## Эксперимент

```bash
uv run --frozen plotfinder queries --catalog data/full/catalog.jsonl --output data/queries
uv run --frozen plotfinder evaluate --catalog data/full/catalog.jsonl \
  --queries data/queries --split dev --output runs/dev
uv run --frozen plotfinder evaluate --catalog data/full/catalog.jsonl \
  --queries data/queries --split test --output runs/test
```

Seed 2026 задаёт выбор по хешу ID статьи. В тесте 100 разных статей × 9 преобразований:
JPEG quality 80/40/15, длинная сторона 256/128/64, центральная обрезка 90/75/50% обеих сторон.
Они применяются независимо, преобразованные изображения не индексируются. Для запросов
выбираются только исходники с длинной стороной больше 256 пикселей и реально изменяющими
пиксели преобразованиями. Ещё 20 отдельных статей используются
для настройки, 20 — для ручных скриншотов. Версии одной arXiv-статьи не пересекают наборы.

Сначала записываются expected IDs и причины релевантности, затем хеши картинок и разметки.
После фиксации менять их нельзя: оценка отклонит несовпадение. Повторный эксперимент
пишется в новую папку. Не выбирайте запросы после просмотра удачных ответов.

pHash: ImageHash, 64 бита, та же обработка до 224×224, точное расстояние Хэмминга;
при равных расстояниях первым идёт меньший ID. Он работает локально, вне Triton.
`metrics.json` содержит Hit@1/Hit@5 по искажениям и общий результат, p50/p95 времени энкодера,
сетевого поиска и полного pHash. `results.jsonl` сохраняет **все** запросы и ответы.
`report.html` — автономная галерея шести случаев с картинками, `cases.jsonl` — их данные.
Если какой-то тип исхода не встретился, он не выдумывается. Визуальные объяснения пишутся
после просмотра; отчёт не генерирует их автоматически.

### Ручные скриншоты

`data/queries/manual-template.jsonl` заранее фиксирует 20 нужных фигур и статей.
Откройте их PDF и сохраните реальные скриншоты с полями страницы, соседним текстом и неровной
обрезкой. Имена файлов указаны в template, например `manual-417.png`. В `annotations.json`
запишите объяснение для каждого query ID: `{"manual-417": "Стр. 4, Figure 2; захвачены подпись и правое поле"}`.

Для воспроизведения вручную выбранных областей есть `scripts/capture-pdfs.py`.
Он принимает JSON-план с `query_id`, номером `page`, рамкой `box: [left, top, right, bottom]`
в PDF-пунктах и `reason`. PDF точной версии статьи должен называться `PAPER_ID.pdf`.
Сначала визуально проверьте страницу и соответствие фигуры, затем задайте рамку.
Скрипт сохраняет SHA-256 PDF и скриншотов, версию Poppler и координаты; поисковых запросов
на этом этапе нет. Нужен `pdftoppm` из Poppler:

```bash
uv run --frozen python scripts/capture-pdfs.py --plan data/capture-plan.json \
  --pdfs data/pdfs --output data/screenshots
```

```bash
uv run --frozen plotfinder manual --catalog data/full/catalog.jsonl \
  --automatic data/queries --screenshots data/screenshots \
  --annotations data/screenshots/annotations.json --output data/manual
uv run --frozen plotfinder evaluate --catalog data/full/catalog.jsonl \
  --queries data/manual --split manual --output runs/manual
```

Импорт требует все выбранные скриншоты и пояснения. Синтетические искажения не выдаются
за ручные скриншоты. В готовой сдаче все 20 областей уже зафиксированы и оценены;
их план и происхождение находятся в `reports/full/manual`.

## Один реальный ответ сервера

Запрос — область PDF с графиком и подписью; ожидаемый ID записан заранее: **58396**.

![Скриншот запроса](reports/full/example/query.png)

```bash
uv run --frozen plotfinder search data/manual/images/manual-58396.png \
  --catalog data/full/catalog.jsonl --url localhost:8000
```

Ответ: `[58396, 86123, 90698, 46522, 39382]`. [Полный JSON](reports/full/example-search.json).

| Место / ID | Изображение | Статья |
|---|---|---|
| 1 / 58396 | ![58396](reports/full/example/58396.png) | [Classification via Tensor Decompositions of Echo State Networks](https://arxiv.org/abs/1708.07147v1) |
| 2 / 86123 | ![86123](reports/full/example/86123.png) | [Operational Neural Networks](https://arxiv.org/abs/1902.11106v2) |
| 3 / 90698 | ![90698](reports/full/example/90698.png) | [UAV Swarm-Enabled Aerial CoMP: A Physical Layer Security Perspective](https://arxiv.org/abs/1905.05449v2) |
| 4 / 46522 | ![46522](reports/full/example/46522.png) | [Employing Game theory and Multilevel Analysis to Predict the Factors that affect Collaborative Learning Outcomes: An Empirical Study](https://arxiv.org/abs/1610.05075v1) |
| 5 / 39382 | ![39382](reports/full/example/39382.png) | [KLMAT: A Kernel Least Mean Absolute Third Algorithm](https://arxiv.org/abs/1603.03564v3) |

Источник найден первым. Остальные четыре — визуально похожие кандидаты, не релевантные
ответы по разметке. В галереях отчёта отдельно разобраны неудачные запросы.

## Передача результата

В Git входят код, `uv.lock`, конфигурация Triton, тесты и описание фактически проведённых
проверок. В отдельный архив передаются `data/full` (каталог, PNG, индекс, manifest и необходимые
для проверки файлы), фиксированные запросы и папки `runs`. Сохраните SHA-256 архива и доступную
проверяющему ссылку. Скрипты повторной сборки нужны даже при передаче готового индекса.

После всех прогонов `uv run --frozen plotfinder bundle` создаёт архив и JSON с SHA-256.
Команда требует полный каталог, 900 автоматических и 20 ручных запросов, соответствующие
результаты оценки и успешные проверки перезапуска. Упаковка пилота как готовой сдачи запрещена.

Готовая сдача: ветка `codex/plotfinder`; точный коммит закреплён тегом
[`plotfinder-2026-12-02`](https://github.com/Shibaev-am/mlops/releases/tag/plotfinder-2026-12-02).
Пример сетевого ответа приведён выше, измерения и ошибки — в `VALIDATION.md`.
Необходимого минимума Hit@5 в задании нет.

Данные SciCap распространяются авторами под CC BY-NC-SA 4.0, для некоммерческого использования.
При передаче изображений сохраняйте указание источника и лицензии. Цитирование:
Hsu, Giles, Huang (2021), *SciCap: Generating Captions for Scientific Figures*.

Источники: [SciCap](https://github.com/tingyaohsu/SciCap),
[DINOv2 small](https://huggingface.co/facebook/dinov2-small),
[FAISS](https://github.com/facebookresearch/faiss/wiki/Getting-started),
[Triton Python backend](https://github.com/triton-inference-server/python_backend),
[ImageHash](https://github.com/JohannesBuchner/imagehash).
