"""Сервис персональных рекомендаций музыкальных треков (этап 4 проекта).

Отдаёт рекомендации по идентификатору пользователя, смешивая офлайн-рекомендации
(посчитаны заранее в recommendations.ipynb) с онлайн-рекомендациями, которые строятся
по последним прослушанным трекам из i2i-таблицы похожих треков.

Запуск:
    uvicorn recommendations_service:app --host 0.0.0.0 --port 8000

Артефакты читаются через каталог storage/ (локальное зеркало S3-бакета); если файла
нет локально, а в .env заданы ключи S3 — он скачивается из бакета.
"""

from __future__ import annotations

import logging
import os
import sys
from collections import Counter, deque
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from fastapi import FastAPI, Query
from pydantic import BaseModel, Field

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ---------------------------------------------------------------- настройки

LOCAL_STORE = Path(os.getenv("LOCAL_STORE", "storage"))
DATA_PREFIX = "recsys/data"
RECS_PREFIX = "recsys/recommendations"

DEFAULT_K = int(os.getenv("RECS_K", "10"))
MAX_K = 100
N_LAST_EVENTS = int(os.getenv("N_LAST_EVENTS", "5"))        # сколько последних прослушиваний учитываем
SIMILAR_PER_EVENT = int(os.getenv("SIMILAR_PER_EVENT", "10"))  # сколько похожих берём на каждое
EVENTS_PER_USER = int(os.getenv("EVENTS_PER_USER", "50"))   # глубина онлайн-истории на пользователя

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(message)s",
    handlers=[logging.FileHandler("service.log", encoding="utf-8"),
              logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("recsys")

# ---------------------------------------------------------------- хранилище


def fetch(key: str) -> Path:
    """Путь к локальной копии артефакта; при отсутствии — скачивание из S3."""
    path = LOCAL_STORE / key
    if path.exists():
        return path
    bucket = os.getenv("S3_BUCKET_NAME")
    if not bucket:
        raise FileNotFoundError(
            f"нет файла {path} и не заданы ключи S3 — сначала выполните recommendations.ipynb")
    import boto3
    from botocore.config import Config
    path.parent.mkdir(parents=True, exist_ok=True)
    # botocore берёт настройки прокси из системы (в Windows — из реестра), отключаем явно
    client = boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net"),
        region_name=os.getenv("S3_REGION", "ru-central1"),
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
        config=Config(proxies={}),
    )
    logger.info("скачиваю s3://%s/%s", bucket, key)
    client.download_file(bucket, key, str(path))
    return path


# ---------------------------------------------------------------- структуры данных


class RankedIndex:
    """Таблица «ключ -> упорядоченный список значений».

    Данные хранятся в numpy-массивах, отсортированных по ключу, поэтому выдача
    для одного ключа находится двумя бинарными поисками, без словарей и копий.
    """

    def __init__(self, keys: np.ndarray, items: np.ndarray, scores: np.ndarray):
        if not np.all(np.diff(keys) >= 0):
            order = np.argsort(keys, kind="stable")
            keys, items, scores = keys[order], items[order], scores[order]
        self.keys, self.items, self.scores = keys, items, scores

    @classmethod
    def from_parquet(cls, path: Path, key_col: str, item_col: str, score_col: str = "score"):
        table = pq.read_table(path, columns=[key_col, item_col, score_col])
        return cls(table.column(key_col).to_numpy(),
                   table.column(item_col).to_numpy(),
                   table.column(score_col).to_numpy())

    def get(self, key: int, k: int) -> tuple[list[int], list[float]]:
        lo = int(np.searchsorted(self.keys, key, side="left"))
        hi = int(np.searchsorted(self.keys, key, side="right"))
        if lo == hi:
            return [], []
        hi = min(hi, lo + k)
        return self.items[lo:hi].tolist(), self.scores[lo:hi].tolist()

    @property
    def n_keys(self) -> int:
        return int(len(np.unique(self.keys)))


class Catalog:
    """Названия треков и исполнителей — чтобы ответы сервиса были читаемыми."""

    def __init__(self, path: Path):
        table = pq.read_table(path, columns=["track_id", "track_name", "artist_names"])
        ids = table.column("track_id").to_numpy()
        order = np.argsort(ids)
        self.ids = ids[order]
        idx = pa.array(order)
        self.names = table.column("track_name").combine_chunks().take(idx)
        self.artists = pc.list_element(table.column("artist_names").combine_chunks(), 0).take(idx)

    def describe(self, track_ids: list[int]) -> list[dict]:
        out = []
        for track_id in track_ids:
            pos = int(np.searchsorted(self.ids, track_id))
            known = pos < len(self.ids) and int(self.ids[pos]) == int(track_id)
            out.append({
                "track_id": int(track_id),
                "track_name": self.names[pos].as_py() if known else None,
                "artist": self.artists[pos].as_py() if known else None,
            })
        return out


class EventStore:
    """Онлайн-история: последние прослушанные треки по пользователям (в памяти процесса)."""

    def __init__(self, maxlen: int = EVENTS_PER_USER):
        self._store: dict[int, deque] = {}
        self._maxlen = maxlen

    def put(self, user_id: int, track_id: int) -> list[int]:
        events = self._store.setdefault(user_id, deque(maxlen=self._maxlen))
        if track_id in events:          # повторное прослушивание поднимаем наверх
            events.remove(track_id)
        events.appendleft(track_id)
        return list(events)

    def get(self, user_id: int, k: int | None = None) -> list[int]:
        events = list(self._store.get(user_id, ()))
        return events[:k] if k else events

    @property
    def n_users(self) -> int:
        return len(self._store)


# ---------------------------------------------------------------- логика рекомендаций

state: dict = {}
stats: Counter = Counter()


def load_artifacts() -> None:
    logger.info("загрузка артефактов из %s", LOCAL_STORE.resolve())
    offline = RankedIndex.from_parquet(
        fetch(f"{RECS_PREFIX}/recommendations.parquet"), "user_id", "track_id")
    similar = RankedIndex.from_parquet(
        fetch(f"{RECS_PREFIX}/similar.parquet"), "track_id", "similar_track_id")
    popular_table = pq.read_table(fetch(f"{RECS_PREFIX}/top_popular.parquet"))
    popular = popular_table.column("track_id").to_numpy().tolist()
    catalog = Catalog(fetch(f"{DATA_PREFIX}/items.parquet"))

    state.update(offline=offline, similar=similar, popular=popular,
                 catalog=catalog, events=EventStore())
    logger.info("офлайн-рекомендации: %s строк для %s пользователей",
                f"{len(offline.keys):,}", f"{offline.n_keys:,}")
    logger.info("похожие треки: %s пар для %s треков",
                f"{len(similar.keys):,}", f"{similar.n_keys:,}")
    logger.info("топ популярных: %s треков | каталог: %s треков",
                len(popular), f"{len(catalog.ids):,}")


def offline_recommendations(user_id: int, k: int) -> list[int]:
    items, _ = state["offline"].get(user_id, k)
    return items


def online_recommendations(user_id: int, k: int) -> list[int]:
    """Похожие треки к последним прослушанным: свежее прослушивание весит больше."""
    events = state["events"].get(user_id, N_LAST_EVENTS)
    if not events:
        return []
    best: dict[int, float] = {}
    for position, track_id in enumerate(events):
        items, scores = state["similar"].get(track_id, SIMILAR_PER_EVENT)
        weight = 1.0 / (position + 1)
        for item, score in zip(items, scores):
            value = float(score) * weight
            if value > best.get(item, -1.0):
                best[item] = value
    for listened in state["events"].get(user_id):       # учитываем историю: уже слушал — не советуем
        best.pop(listened, None)
    ranked = sorted(best.items(), key=lambda pair: -pair[1])[:k]
    return [item for item, _ in ranked]


def blend(online: list[int], offline: list[int], k: int) -> list[tuple[int, str]]:
    """Чередование: чётные позиции (0, 2, 4, ...) — онлайн, нечётные — офлайн.

    Если один из списков закончился, добираем из другого; дубликаты отбрасываем.
    """
    result: list[tuple[int, str]] = []
    seen: set[int] = set()
    cursor = {"online": 0, "offline": 0}
    lists = {"online": online, "offline": offline}

    def take(source: str) -> bool:
        """Взять из источника первый ещё не выбранный трек."""
        items = lists[source]
        while cursor[source] < len(items) and items[cursor[source]] in seen:
            cursor[source] += 1
        if cursor[source] >= len(items):
            return False
        track_id = items[cursor[source]]
        cursor[source] += 1
        seen.add(track_id)
        result.append((track_id, source))
        return True

    while len(result) < k:
        # предпочтительный источник определяется позицией; если в нём кандидатов
        # не осталось — берём из второго, поэтому пропуск дубликата не ломает чередование
        order = ("online", "offline") if len(result) % 2 == 0 else ("offline", "online")
        if not (take(order[0]) or take(order[1])):
            break
    return result


def build_response(user_id: int, k: int, pairs: list[tuple[int, str]], strategy: str) -> dict:
    tracks = state["catalog"].describe([track_id for track_id, _ in pairs])
    for track, (_, source) in zip(tracks, pairs):
        track["source"] = source
    return {"user_id": user_id, "k": k, "strategy": strategy,
            "n_recommendations": len(tracks), "recommendations": tracks}


# ---------------------------------------------------------------- приложение


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_artifacts()
    logger.info("сервис рекомендаций готов")
    yield
    logger.info("сервис остановлен; статистика: %s", dict(stats))


app = FastAPI(title="Сервис рекомендаций Яндекс Музыки", version="1.0", lifespan=lifespan)


class Event(BaseModel):
    user_id: int = Field(..., description="идентификатор пользователя")
    track_id: int = Field(..., description="идентификатор прослушанного трека")


@app.get("/health")
async def health():
    return {"status": "ok",
            "users_with_offline_recs": state["offline"].n_keys,
            "tracks_with_similar": state["similar"].n_keys,
            "users_with_online_history": state["events"].n_users}


@app.post("/put_event")
async def put_event(event: Event):
    """Зарегистрировать прослушивание — пополняет онлайн-историю пользователя."""
    history = state["events"].put(event.user_id, event.track_id)
    stats["events_received"] += 1
    logger.info("событие: пользователь %s прослушал трек %s", event.user_id, event.track_id)
    return {"user_id": event.user_id, "track_id": event.track_id, "history_size": len(history)}


@app.get("/get_events")
async def get_events(user_id: int, k: int = Query(DEFAULT_K, ge=1, le=MAX_K)):
    """Онлайн-история пользователя: последние прослушанные треки."""
    events = state["events"].get(user_id, k)
    return {"user_id": user_id, "n_events": len(events),
            "events": state["catalog"].describe(events)}


@app.get("/top_popular")
async def top_popular(k: int = Query(DEFAULT_K, ge=1, le=MAX_K)):
    """Неперсональная выдача — топ популярных треков."""
    return {"k": k, "recommendations": state["catalog"].describe(state["popular"][:k])}


@app.get("/similar")
async def similar(track_id: int, k: int = Query(DEFAULT_K, ge=1, le=MAX_K)):
    """Похожие треки (i2i) — основа онлайн-рекомендаций."""
    items, scores = state["similar"].get(track_id, k)
    tracks = state["catalog"].describe(items)
    for track, score in zip(tracks, scores):
        track["score"] = round(float(score), 4)
    return {"track_id": track_id, "n_similar": len(tracks), "similar": tracks}


@app.get("/recommendations_offline")
async def recommendations_offline(user_id: int, k: int = Query(DEFAULT_K, ge=1, le=MAX_K)):
    """Только офлайн-часть: персональные рекомендации, посчитанные заранее."""
    items = offline_recommendations(user_id, k)
    return build_response(user_id, k, [(item, "offline") for item in items], "offline")


@app.get("/recommendations_online")
async def recommendations_online(user_id: int, k: int = Query(DEFAULT_K, ge=1, le=MAX_K)):
    """Только онлайн-часть: похожие треки к последним прослушанным."""
    items = online_recommendations(user_id, k)
    return build_response(user_id, k, [(item, "online") for item in items], "online")


@app.get("/recommendations")
async def recommendations(user_id: int, k: int = Query(DEFAULT_K, ge=1, le=MAX_K)):
    """Итоговая выдача: смесь онлайн- и офлайн-рекомендаций.

    Онлайн-часть строится по последним прослушанным трекам, офлайн-часть берётся из
    заранее посчитанного personal-файла. Треки, которые пользователь только что слушал,
    из выдачи исключаются. Если персональных рекомендаций нет и истории нет —
    отдаём топ популярных.
    """
    stats["requests"] += 1
    listened = set(state["events"].get(user_id))
    online = [t for t in online_recommendations(user_id, k) if t not in listened]
    offline = [t for t in offline_recommendations(user_id, k) if t not in listened]

    if online and offline:
        strategy = "blended"
    elif offline:
        strategy = "offline_only"
    elif online:
        strategy = "online_only"
    else:
        strategy = "popular_fallback"

    if strategy == "popular_fallback":
        pairs = [(t, "popular") for t in state["popular"][:k] if t not in listened][:k]
    else:
        pairs = blend(online, offline, k)
        if len(pairs) < k:          # добиваем популярным, если кандидатов не хватило
            chosen = {t for t, _ in pairs} | listened
            pairs += [(t, "popular") for t in state["popular"] if t not in chosen][:k - len(pairs)]

    stats[strategy] += 1
    for _, source in pairs:
        stats[f"items_{source}"] += 1
    logger.info("рекомендации: пользователь %s | стратегия %s | онлайн-история %s треков | выдано %s",
                user_id, strategy, len(listened), len(pairs))
    return build_response(user_id, k, pairs, strategy)


@app.get("/stats")
async def service_stats():
    """Счётчики обращений — какой стратегией и из каких источников отдавались рекомендации."""
    return {"stats": dict(stats)}


if __name__ == "__main__":
    # равнозначно команде: uvicorn recommendations_service:app --host 0.0.0.0 --port 8000
    import uvicorn
    uvicorn.run(app, host=os.getenv("HOST", "0.0.0.0"), port=int(os.getenv("PORT", "8000")))
