"""Тестирование сервиса рекомендаций (этап 4 проекта).

Проверяет три сценария:
  1) пользователь без персональных рекомендаций ("холодный");
  2) пользователь с персональными рекомендациями, но без онлайн-истории;
  3) пользователь с персональными рекомендациями и онлайн-историей.

Сервис должен быть запущен заранее:
    uvicorn recommendations_service:app --host 0.0.0.0 --port 8000

Запуск теста (вывод дублируется в test_service.log):
    python test_service.py | tee test_service.log

Адрес сервиса и идентификаторы пользователей можно переопределить переменными
окружения SERVICE_URL, USER_COLD, USER_OFFLINE, USER_ONLINE.
"""

from __future__ import annotations

import os
import sys
import time

import requests

if hasattr(sys.stdout, "reconfigure"):      # чтобы test_service.log был в UTF-8 на любой ОС
    sys.stdout.reconfigure(encoding="utf-8")

BASE_URL = os.getenv("SERVICE_URL", "http://127.0.0.1:8000").rstrip("/")
K = int(os.getenv("RECS_K", "10"))

# Пользователи подобраны по артефактам, посчитанным в recommendations.ipynb:
#   47     — есть в events, но слушал только в тестовом периоде, истории в train нет,
#            поэтому персональных рекомендаций для него не существует;
#   507460 — 51 трек в истории, 10 персональных рекомендаций;
#   1000   — 10 персональных рекомендаций, онлайн-историю создаём в ходе теста.
USER_COLD = int(os.getenv("USER_COLD", "47"))
USER_OFFLINE = int(os.getenv("USER_OFFLINE", "507460"))
USER_ONLINE = int(os.getenv("USER_ONLINE", "1000"))

# «Прослушанные» треки для третьего сценария (популярная рок-подборка):
# Smells Like Teen Spirit — Nirvana, Numb — Linkin Park, Zombie — The Cranberries.
ONLINE_TRACKS = [int(t) for t in os.getenv("ONLINE_TRACKS", "53404,178529,37384").split(",")]

LINE = "=" * 78
checks: list[tuple[str, bool, str]] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    checks.append((name, bool(condition), detail))
    print(f"  [{'OK ' if condition else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


def header(title: str) -> None:
    print()
    print(LINE)
    print(title)
    print(LINE)


def get(path: str, **params) -> dict:
    response = requests.get(f"{BASE_URL}{path}", params=params, timeout=30)
    response.raise_for_status()
    return response.json()


def post(path: str, payload: dict) -> dict:
    response = requests.post(f"{BASE_URL}{path}", json=payload, timeout=30)
    response.raise_for_status()
    return response.json()


def show_tracks(items: list[dict], limit: int = 10) -> None:
    if not items:
        print("    (пусто)")
        return
    for position, track in enumerate(items[:limit]):
        source = f"  [{track['source']}]" if "source" in track else ""
        score = f"  score={track['score']}" if "score" in track else ""
        print(f"    {position + 1:2d}. {track['track_id']:>9}  "
              f"{str(track.get('track_name'))[:38]:<38} {str(track.get('artist'))[:22]:<22}"
              f"{source}{score}")


def wait_for_service(timeout: float = 180.0) -> dict:
    header("Ожидание готовности сервиса")
    print(f"адрес сервиса: {BASE_URL}")
    deadline = time.time() + timeout
    last_error = None
    while time.time() < deadline:
        try:
            info = get("/health")
            print(f"сервис отвечает: {info}")
            return info
        except Exception as error:          # сервис ещё поднимается / грузит артефакты
            last_error = error
            time.sleep(2)
    print(f"сервис недоступен за {timeout:.0f} c: {last_error}")
    sys.exit(2)


def scenario_cold_user() -> None:
    header(f"Сценарий 1. Пользователь без персональных рекомендаций (user_id={USER_COLD})")

    offline = get("/recommendations_offline", user_id=USER_COLD, k=K)
    print(f"офлайн-рекомендаций: {offline['n_recommendations']}")
    show_tracks(offline["recommendations"])
    check("персональных рекомендаций для пользователя нет",
          offline["n_recommendations"] == 0)

    online = get("/recommendations_online", user_id=USER_COLD, k=K)
    print(f"онлайн-рекомендаций: {online['n_recommendations']} (история пуста)")
    check("онлайн-рекомендаций тоже нет", online["n_recommendations"] == 0)

    result = get("/recommendations", user_id=USER_COLD, k=K)
    print(f"итоговая выдача: стратегия {result['strategy']}, треков {result['n_recommendations']}")
    show_tracks(result["recommendations"])
    check("сервис вернул рекомендации, а не ошибку", result["n_recommendations"] == K,
          f"получено {result['n_recommendations']} из {K}")
    check("использован фоллбэк на топ популярных", result["strategy"] == "popular_fallback",
          f"стратегия: {result['strategy']}")
    check("все треки помечены источником popular",
          all(track["source"] == "popular" for track in result["recommendations"]))

    popular = get("/top_popular", k=K)
    check("выдача совпадает с топом популярных",
          [t["track_id"] for t in result["recommendations"]]
          == [t["track_id"] for t in popular["recommendations"]])


def scenario_personal_no_history() -> None:
    header(f"Сценарий 2. Персональные рекомендации без онлайн-истории (user_id={USER_OFFLINE})")

    events = get("/get_events", user_id=USER_OFFLINE, k=K)
    print(f"онлайн-история: {events['n_events']} треков")
    check("онлайн-история пуста", events["n_events"] == 0)

    offline = get("/recommendations_offline", user_id=USER_OFFLINE, k=K)
    print(f"офлайн-рекомендаций: {offline['n_recommendations']}")
    show_tracks(offline["recommendations"])
    check("персональные рекомендации найдены", offline["n_recommendations"] > 0,
          f"{offline['n_recommendations']} треков")

    result = get("/recommendations", user_id=USER_OFFLINE, k=K)
    print(f"итоговая выдача: стратегия {result['strategy']}, треков {result['n_recommendations']}")
    show_tracks(result["recommendations"])
    check("выдача персональная, без онлайн-части", result["strategy"] == "offline_only",
          f"стратегия: {result['strategy']}")
    check("в выдаче нет треков из онлайн-части",
          all(track["source"] != "online" for track in result["recommendations"]))
    check("итоговая выдача совпадает с офлайн-рекомендациями",
          [t["track_id"] for t in result["recommendations"]]
          == [t["track_id"] for t in offline["recommendations"]])


def scenario_personal_with_history() -> None:
    header(f"Сценарий 3. Персональные рекомендации и онлайн-история (user_id={USER_ONLINE})")

    before = get("/recommendations", user_id=USER_ONLINE, k=K)
    print(f"до прослушиваний: стратегия {before['strategy']}")
    show_tracks(before["recommendations"])

    print()
    print("регистрируем прослушивания:")
    for track_id in ONLINE_TRACKS:
        answer = post("/put_event", {"user_id": USER_ONLINE, "track_id": track_id})
        similar = get("/similar", track_id=track_id, k=3)
        name = similar["similar"][0] if similar["n_similar"] else {}
        print(f"    трек {track_id} -> история {answer['history_size']} треков; "
              f"похожие начинаются с «{name.get('track_name')}» ({name.get('artist')})")
        check(f"для трека {track_id} есть похожие (i2i)", similar["n_similar"] > 0)

    events = get("/get_events", user_id=USER_ONLINE, k=K)
    print()
    print(f"онлайн-история: {events['n_events']} треков (последнее прослушивание первым)")
    show_tracks(events["events"])
    check("онлайн-история учтена сервисом", events["n_events"] == len(ONLINE_TRACKS))

    online = get("/recommendations_online", user_id=USER_ONLINE, k=K)
    print()
    print(f"онлайн-рекомендаций: {online['n_recommendations']}")
    show_tracks(online["recommendations"])
    check("онлайн-рекомендации появились", online["n_recommendations"] > 0)

    result = get("/recommendations", user_id=USER_ONLINE, k=K)
    sources = [track["source"] for track in result["recommendations"]]
    ids = [track["track_id"] for track in result["recommendations"]]
    print()
    print(f"итоговая выдача: стратегия {result['strategy']}, треков {result['n_recommendations']}")
    show_tracks(result["recommendations"])
    print(f"источники по позициям: {sources}")

    check("выдача смешанная", result["strategy"] == "blended", f"стратегия: {result['strategy']}")
    check("первая позиция — онлайн-рекомендация", sources[0] == "online")
    check("вторая позиция — офлайн-рекомендация", sources[1] == "offline")
    check("обе части весомо представлены в выдаче",
          sources.count("online") >= 3 and sources.count("offline") >= 3,
          f"онлайн {sources.count('online')}, офлайн {sources.count('offline')}")
    check("прослушанные треки исключены из выдачи",
          not set(ids) & set(ONLINE_TRACKS))
    check("дубликатов в выдаче нет", len(ids) == len(set(ids)))
    check("выдача изменилась после прослушиваний",
          ids != [t["track_id"] for t in before["recommendations"]])


def main() -> int:
    print(LINE)
    print("Тестирование сервиса рекомендаций")
    print(f"время запуска: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(LINE)

    wait_for_service()
    scenario_cold_user()
    scenario_personal_no_history()
    scenario_personal_with_history()

    header("Статистика сервиса")
    print(get("/stats")["stats"])

    header("Итог")
    failed = [name for name, ok, _ in checks if not ok]
    print(f"проверок выполнено: {len(checks)}, успешно: {len(checks) - len(failed)}, "
          f"провалено: {len(failed)}")
    for name in failed:
        print(f"  FAIL: {name}")
    print("РЕЗУЛЬТАТ: " + ("все проверки пройдены" if not failed else "есть провалившиеся проверки"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
