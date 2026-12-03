"""Run with: streamlit run app.py. Search always goes through Triton."""

import os
from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError

from plotfinder.client import SearchClient
from plotfinder.common import image_path, load_catalog, read_json
from plotfinder.data import rgb
from plotfinder.encoder import Encoder
from plotfinder.index import SearchIndex

st.set_page_config(page_title="Где я видел этот график?", page_icon="📈", layout="wide")
st.title("Где я видел этот график?")
st.write("Загрузите скриншот графика — найдём похожие изображения и статьи, из которых они взяты.")
catalog = Path(os.environ.get("PLOTFINDER_CATALOG", "data/pilot/catalog.jsonl"))
url = os.environ.get("TRITON_URL", "localhost:8000")


@st.cache_resource
def resources(path, catalog_digest, index_digest):
    index = SearchIndex(Path(path).parent)
    return (
        Encoder(os.environ.get("PLOTFINDER_DEVICE", "cpu")),
        index,
        {row["id"]: row for row in load_catalog(path)},
    )


try:
    manifest = read_json(catalog.parent / "index.json")
except FileNotFoundError:
    st.info("Каталог ещё не подготовлен. Инструкция запуска находится в README проекта.")
    st.stop()

st.caption(f"В каталоге {manifest['count']:,} графиков. Поиск ограничен этой коллекцией SciCap.")
uploaded = st.file_uploader("Скриншот графика", type=["png", "jpg", "jpeg"])
if uploaded is not None:
    try:
        with Image.open(uploaded) as source:
            query = rgb(source)
        st.image(query, caption="Ваш скриншот", width=420)
        if st.button("Найти источник", type="primary"):
            with st.spinner("Ищем похожие графики…"):
                encoder, local, rows = resources(
                    str(catalog), manifest["catalog_sha256"], manifest["index_sha256"]
                )
                vector = encoder.encode([query])[0]
                ids = SearchClient(url).search(vector).tolist()
                if not local.matches(vector, ids):
                    raise ValueError("Сервер использует другой каталог")
            st.subheader("Пять ближайших изображений")
            st.caption(
                "Это кандидаты для проверки: визуальное сходство не гарантирует совпадение источника."
            )
            for column, identity in zip(st.columns(5), ids):
                row = rows[identity]
                with column:
                    st.image(str(image_path(catalog, row)), use_container_width=True)
                    st.write(row["title"])
                    st.caption(f"ID {identity} · {row['figure_id']}")
                    st.link_button("Открыть статью", row["arxiv_url"])
                    with st.expander("Подпись к графику"):
                        st.write(row["caption"])
    except (UnidentifiedImageError, OSError, ValueError) as error:
        st.error(f"Не удалось обработать изображение: {error}")
    except Exception:
        st.error("Поиск недоступен. Проверьте, что сервер запущен и модель готова к работе.")
