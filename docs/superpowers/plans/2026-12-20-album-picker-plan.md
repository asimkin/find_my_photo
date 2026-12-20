# Find My Album (отбор лучших фото с мероприятия) — план реализации

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Из большой папки фото с мероприятия получить подборку 10–20 лучших кадров «история дня» (без серий-дублей, с охватом сцен и времени) через зрячую LLM `gpt-6-luna` с инкрементальным кешем, отчётом и HTML-галереей.

**Architecture:** Новые модули рядом с существующим `search_core.py`, не ломая его: `album_select.py` (чистые функции: балл, dHash, серии, отбор), `album_vlm.py` (подготовка картинки, промпт, HTTP-клиент, разбор ответа), `album_report.py` (копии, манифест, report.md, album.html), `album_core.py` (сбор фото, кеш `analysis.jsonl`, пул потоков, оркестрация), `album_cli.py` + `run_album.sh`. В `build_album` подменяется `analyze_fn`, поэтому ядро и CLI тестируются без сети.

**Tech Stack:** Python 3.9+, stdlib (`urllib.request`, `concurrent.futures`, `html`, `unittest`), существующие зависимости проекта (`pillow`, `opencv-python`, `numpy`, `tqdm`). Новых pip-зависимостей нет.

**Spec:** `C:\Users\a.simkin\.opencode\plan\2026-12-20-album-picker-design-draft.md`

## Global Constraints

- Новые pip-зависимости не добавлять; тесты только на stdlib `unittest`.
- Ключ API — только env `LLM_PROXY_API_KEY`; ключ никогда не печатать и не писать в файлы/кеш/отчёты; заголовки запроса не логировать. Флага `--api-key` и чтения `opencode.json` нет.
- Base URL: env `LLM_PROXY_BASE_URL` или `https://ai-proxy.vk.team/v1`.
- Модель по умолчанию `gpt-6-luna`, `PROMPT_VERSION = "v1"`, цены `$0.10/$0.50` за 1M вход/выход; для других моделей цену не считаем.
- Фото в модель: длинная сторона 768 px, JPEG q85, EXIF-поворот учтён (`ImageOps.exif_transpose`).
- Выход по умолчанию — `<папка фото>/album_picks/`; сбор фото исключает абсолютные пути выходной папки и `<папка>/find_results/`.
- EXIF `DateTimeOriginal` — наивное локальное время; fallback mtime; доля EXIF < 0.8 → предупреждение и отключение корзин/штрафов по времени.
- Коммит после каждого таска; сообщения и UI на русском, идентификаторы кода — как в проекте.
- Прогон тестов: `cd /home/asimkin/Projects/find_my_photo && .venv/bin/python -m unittest discover -s tests -v`.

## Review Focus

1. Кириллица и пробелы в путях (`Для соц сетей`) — копирование, `html.escape` подписей, `urllib.parse.quote` ссылок.
2. Папка фото уже содержит `album_picks/` или `find_results/` от прошлых запусков — эти файлы не попадают во вход и не оплачиваются заново.
3. Обрыв прогона (Ctrl-C, аварийная остановка, фатальная ошибка API) — уже оплаченные анализы остаются в `analysis.jsonl`, повторный запуск их не перезапрашивает.
4. Странный ответ модели (```json-обёртка, `beauty=11`, неизвестный `scene`, `<script>` в `caption`) — валидируется, зажимается, экранируется.
5. Фатальные ошибки API (401/403, 429 `limit on your personal key has been exceeded`, 10 ошибок фото подряд) — пул останавливается, кеш сброшен на диск, сообщение понятное и без ключа.

---

### Task 1: Чистая логика отбора `album_select.py`

**Files:**
- Create: `album_select.py`
- Test: `tests/test_album_select.py`
- Copy spec в репозиторий: `docs/superpowers/specs/2026-12-20-album-picker-design.md` (из файла спеки выше, тот же текст)

**Interfaces:**
- Produces:
  - `VALID_SCENES = ("stage","people","food","interior","exterior","group","detail","other")`
  - `VALID_ISSUES = ("blur","closed_eyes","bad_crop","overexposed","underexposed","noise","obstruction")`
  - `ISSUE_PENALTIES: dict[str, float] = {"blur": 2.0, "closed_eyes": 1.5, "obstruction": 1.0, "bad_crop": 1.0, "overexposed": 1.0, "underexposed": 1.0, "noise": 0.5}`
  - `BAD_QUALITY_PENALTY = 4.0`
  - `score_photo(photo: dict) -> float` — `0.55*beauty + 0.45*interest` минус штрафы (`quality=="bad"` −4; каждый известный issue; неизвестные игнорировать)
  - `dhash64(image) -> int` — PIL Image: grayscale, resize 9×8, сравнение соседних по горизонтали (64 бита)
  - `hamming64(a: int, b: int) -> int`
  - `series_cluster(items: list[dict], max_span_sec: int = 120, max_hash_dist: int = 10) -> list[list[dict]]` — `items` имеют `path`, `taken_at` (float epoch), `dhash` (int); сортировка по `(taken_at, path)`; новый кадр в текущей серии, только если `taken_at - series_start_taken_at <= max_span_sec` **и** `hamming64(dhash, anchor_dhash) <= max_hash_dist` (якорь — первый кадр серии), иначе новая серия
  - `select_best(photos: list[dict], count: int = 15, min_category_score: float = 5.0, time_reliable: bool = True, reserve_n: int = 10) -> dict` — `photos`: `path, taken_at, scene, caption, beauty, interest, quality, issues, series_id`; возвращает `{"selected": [...], "reserve": [...], "reasons": {path: str}, "warnings": [str]}`; selected — по хронологии, reserve — до `reserve_n` лучших не выбранных уникальных серий (не `bad`) по убыванию score

Алгоритм `select_best` (дословно из спеки, п. «Отбор N»):
1. Кандидат от серии — лучший по `score_photo` (тай-брейк `(-score, taken_at, path)`). Ошибки/невалидные фото в `photos` не передаются.
2. Корзины при `time_reliable=True`: `t_min=min(taken_at)`, `span=t_max-t_min`, `width=span/count` (если `span>0`), `bucket = min(count-1, int((taken_at-t_min)/width))`; при `time_reliable=False` корзин нет.
3. Категории (`scene != "other"`): лучший кадр категории среди `quality != "bad"` и `score >= min_category_score`; если категорий больше `count` — топ-`count` категорий по лучшему баллу (тай-брейк по имени сцены).
4. Добор: пока `len < count`, среди оставшихся уникальных серий (сначала не `bad`; если такие кончились — с предупреждением берём `bad`) максимизируем `score − 1.5*(в категории уже ≥2) − tp`, где `tp` = 0 / 0.5 / 2.0 при 0 / 1 / ≥2 выбранных в корзине; пока есть кандидаты из некорзинных (≤1 выбран) — кандидаты из корзин с ≥2 пропускаются (жёсткий потолок 2 на корзину), если иначе пусто — ослабляем корзину с предупреждением. Тай-брейк `(-adjusted, taken_at, path)`.
5. `reasons[path]`: `"cat-first:<scene>"` или `"fill"` + перечисление сработавших штрафов (`"cat>=2"`, `"bucket>=2"`, `"bucket=1"`).
6. Если unique-серий меньше `count` — предупреждение `"мало уникальных серий: X < N"`.

- [ ] **Step 1: Написать падающие тесты `tests/test_album_select.py`**

Тесты (unittest, без сети):
```python
import unittest
from PIL import Image
import album_select as S

class ScoreTest(unittest.TestCase):
    def test_formula_and_penalties(self):
        base = {"beauty": 8, "interest": 6, "quality": "good", "issues": []}
        self.assertAlmostEqual(S.score_photo(base), 0.55*8 + 0.45*6)
        self.assertAlmostEqual(S.score_photo({**base, "quality": "bad"}), 0.55*8 + 0.45*6 - 4)
        self.assertAlmostEqual(S.score_photo({**base, "issues": ["blur", "noise", "nope"]}), 0.55*8 + 0.45*6 - 2.5)

class HashTest(unittest.TestCase):
    def test_dhash_stable_and_distance(self):
        a = S.dhash64(Image.new("L", (16, 16), 0)); self.assertEqual(S.hamming64(a, a), 0)
        # вертикальные полосы vs инвертированные: hamming == 64
        ...  # собрать картинки через Image.new + putpixel
        self.assertEqual(S.hamming64(b1, b2), 64)

class SeriesTest(unittest.TestCase):
    def test_anchor_no_chaining(self):
        items = [{"path": "a", "taken_at": 0, "dhash": 0},
                 {"path": "b", "taken_at": 100, "dhash": 0},
                 {"path": "c", "taken_at": 200, "dhash": 0}]
        groups = S.series_cluster(items, max_span_sec=120, max_hash_dist=10)
        self.assertEqual([[x["path"] for x in g] for g in groups], [["a", "b"], ["c"]])
    def test_hash_breaks_series(self):
        ...  # b t=10 с dhash=(1<<64)-1 при max_hash_dist=10 → отдельная серия

class SelectTest(unittest.TestCase):
    # помощник _p(path, t, scene, beauty, interest, quality="good", series=0, issues=())
    def test_category_coverage_and_chronology(self): ...
    def test_low_score_or_bad_category_not_forced(self): ...  # detail score<5 не попадает
    def test_more_categories_than_count_picks_top_categories(self): ...  # count=2, 4 сцены
    def test_bucket_cap_two_and_deterministic(self): ...
        # 15 фото в span=400, count=4, 8 сильных в bucket 0 + по одному в bucket 1..3
        # проверка: в bucket 0 ≤ 2; перестановка входа даёт тот же результат
    def test_time_unreliable_disables_buckets(self): ...
    def test_fewer_series_than_count_warns(self): ...
    def test_reserve_no_bad_and_sorted(self): ...
```
Тесты должны включать все пять пунктов Review Focus, относящихся к этому модулю (кириллица в path в тай-брейке — ок; детерминизм).

- [ ] **Step 2: Запустить тесты — убедиться, что падают (модуля нет)**

Run: `.venv/bin/python -m unittest tests.test_album_select -v`
Expected: FAIL/ERROR `ModuleNotFoundError: No module named 'album_select'`.

- [ ] **Step 3: Реализовать `album_select.py` по интерфейсу и алгоритму выше**

Формулы баллов и штрафов — константы из интерфейса; никакого I/O и сети в модуле. `select_best` не мутирует входные dict (копировать/собирать новые).

- [ ] **Step 4: Запустить тесты — PASS**

Run: `.venv/bin/python -m unittest tests.test_album_select -v`
Expected: OK, все тесты зелёные.

- [ ] **Step 5: Скопировать спеку в `docs/superpowers/specs/2026-12-20-album-picker-design.md`, создать `tests/__init__.py`, закоммитить**

```bash
git add album_select.py tests/__init__.py tests/test_album_select.py docs/superpowers/specs/2026-12-20-album-picker-design.md
git commit -m "feat(album): pure scoring, dHash series clustering and story selection"
```

---

### Task 2: Клиент модели `album_vlm.py`

**Files:**
- Create: `album_vlm.py`
- Test: `tests/test_album_vlm.py`

**Interfaces:**
- Produces:
  - `DEFAULT_MODEL = "gpt-6-luna"`, `DEFAULT_BASE_URL = "https://ai-proxy.vk.team/v1"`, `PROMPT_VERSION = "v1"`, `MODEL_PRICES = {"gpt-6-luna": (0.10, 0.50)}`
  - `class VlmError(Exception)`, `class FatalVlmError(VlmError)`
  - `resolve_api_key(env=None) -> str` — из `LLM_PROXY_API_KEY`; пусто → `FatalVlmError("Не задана переменная окружения LLM_PROXY_API_KEY")`
  - `resolve_base_url(env=None) -> str` — `LLM_PROXY_BASE_URL` или дефолт
  - `read_exif_time(path) -> float | None` — `DateTimeOriginal` (36867) из `get_ifd(0x8769)` или верхнего уровня, `%Y:%m:%d %H:%M:%S` → `datetime.timestamp()`; ошибки/нет тега → `None`
  - `prepare_image_bytes(path, max_side=768, quality=85) -> tuple[bytes, int]` — `Image.open` → `ImageOps.exif_transpose` → RGB → `thumbnail((max_side, max_side))` → JPEG q85 в `BytesIO`; `dhash64` с того же открытого изображения (до/после transpose — одинаково для читаемости)
  - `build_request_body(jpeg: bytes, model: str = DEFAULT_MODEL, use_json_format: bool = True) -> dict` — `messages`: system (роль эксперта-фотографа, отвечай только JSON) + user `[{"type":"text","text": <просьба оценить и вернуть строго схему>}, {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,..."}}]`; `temperature: 0.2`; при `use_json_format` — `response_format: {"type":"json_object"}`
  - `parse_analysis_response(content: str) -> dict` — снять ```-обёртку, вырезать первый `{...}`; поля: `scene` (whitelist, иначе `other`), `caption` (str, strip, ≤200 символов), `beauty`/`interest` (int, зажим 1..10, float/числовая строка допустимы), `quality` (good/ok/bad, иначе `ok`), `issues` (только из `VALID_ISSUES`); не удалось распарсить/нет `beauty`/`interest` → `VlmError`
  - `call_vlm(jpeg: bytes, *, api_key: str, base_url: str | None = None, model: str = DEFAULT_MODEL, timeout: int = 60, max_attempts: int = 4, sleep=time.sleep, opener=urllib.request.urlopen) -> dict` — возвращает `{"analysis": dict, "usage": {"prompt_tokens": int, "completion_tokens": int}}`; `401/403` → `FatalVlmError`; `429` с `limit on your personal key has been exceeded` в теле → `FatalVlmError` (1 вызов, без ретраев); прочие 429/5xx/URLError/таймаут → ретрай до `max_attempts` (`Retry-After` или 1/2/4 + джиттер); `400` с `response_format` в теле → один повтор с `use_json_format=False`; невалидный JSON в контенте → одна повторная попытка с уточняющим сообщением, затем `VlmError`; текст ошибок не содержит ключ и заголовки запроса (только статус и ≤200 символов тела)

- [ ] **Step 1: Написать падающие тесты `tests/test_album_vlm.py`**

Тесты:
```python
import io, json, tempfile, unittest, urllib.error
from PIL import Image
import album_vlm as V

class ParseTest(unittest.TestCase):
    def test_fenced_and_clamped(self):
        content = '```json\n{"scene":"stadium","caption":"  Зал  ","beauty":11,"interest":"4","quality":"weird","issues":["blur","x"]}\n```'
        a = V.parse_analysis_response(content)
        self.assertEqual(a["scene"], "other"); self.assertEqual(a["beauty"], 10)
        self.assertEqual(a["interest"], 4); self.assertEqual(a["quality"], "ok")
        self.assertEqual(a["issues"], ["blur"]); self.assertEqual(a["caption"], "Зал")
    def test_missing_required_raises(self):
        with self.assertRaises(V.VlmError): V.parse_analysis_response('{"scene":"people"}')
        with self.assertRaises(V.VlmError): V.parse_analysis_response('not json')

class ImageTest(unittest.TestCase):
    def test_exif_time_and_resize(self): ...
        # EXIF 2026:11:20 18:00:00 (и верхний тег, и через get_ifd); поворот orientation=6;
        # после prepare_image_bytes длинная сторона <= 768, JPEG читается PIL
class HttpTest(unittest.TestCase):
    def test_success_and_usage(self): ...      # фейковый opener возвращает content+usage
    def test_401_fatal_no_retry(self): ...     # opener called once, FatalVlmError
    def test_429_personal_key_limit_fatal_no_retry(self): ...  # тело с фразой, 1 вызов
    def test_429_tpm_retries_with_retry_after(self): ...       # sleep получил Retry-After
    def test_500_retries_then_vlm_error(self): ...             # max_attempts вызовов
    def test_400_response_format_fallback(self): ...           # 2-й запрос без response_format
    def test_bad_content_retried_once(self): ...               # 2 вызова, затем VlmError
    def test_message_never_contains_key(self): ...
```

- [ ] **Step 2: Запустить — падает**

Run: `.venv/bin/python -m unittest tests.test_album_vlm -v`
Expected: ERROR `No module named 'album_vlm'`.

- [ ] **Step 3: Реализовать `album_vlm.py`**

HTTP через `urllib.request.Request` + `opener(req, timeout=timeout)`; тело ответа читать как bytes/JSON; `HTTPError` ловить, тело читать через `e.read()` один раз. Текст системного/пользовательского промпта — на русском, с точной JSON-схемой из спеки (без `has_people`). `usage` отсутствует → нули.

- [ ] **Step 4: Тесты PASS + закоммитить**

Run: `.venv/bin/python -m unittest tests.test_album_vlm -v`
```bash
git add album_vlm.py tests/test_album_vlm.py
git commit -m "feat(album): VLM client with robust JSON parsing and API error policy"
```

---

### Task 3: Вывод результата `album_report.py`

**Files:**
- Create: `album_report.py`
- Test: `tests/test_album_report.py`

**Interfaces:**
- Consumes: `MODEL_PRICES` из `album_vlm.py`
- Produces:
  - `estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float | None`
  - `render_report_md(selected: list[dict], report_meta: dict) -> str`
  - `render_html(selected: list[dict], reserve: list[dict], report_meta: dict) -> str`
  - `write_outputs(output_dir: str, selected: list[dict], reserve: list[dict], report_meta: dict) -> dict` — возвращает `{"output_folder": str, "copied": int, "manifest": list[str]}`
  - В `selected`/`reserve` элементы содержат минимум: `path, basename, taken_at, scene, caption, beauty, interest, quality, issues, score, reason` (reason только у selected); `report_meta`: `total, analyzed, cached, failed, elapsed, tokens: {"prompt": int, "completion": int}, cost, warnings: list[str], cluster_sizes: dict[int,int], time_range: (str, str) | None, model, output_dir`
  - Поведение `write_outputs`: прочитать `<output>/album_manifest.json` (список basenames); удалить перечисленные файлы в `output_dir` (только basename, без выхода из папки); скопировать `selected` по хронологии как `01_<basename>`… с ведущими нулями по ширине `max(2, len(str(len(selected))))`; записать новый `album_manifest.json`; записать `report.md` и `album.html`
  - `render_html`: все текстовые поля через `html.escape(..., quote=True)`; `src` — `urllib.parse.quote(basename)` (относительная ссылка); без CDN/JS; выбранные + блок «запасные»; если reserve пуст — блок не выводится

- [ ] **Step 1: Написать падающие тесты `tests/test_album_report.py`**

Тесты:
```python
class OutputTest(unittest.TestCase):
    def test_copy_order_prefix_and_manifest(self): ... # 2 фото → 01_a.jpg, 02_b.jpg, манифест
    def test_second_run_removes_stale_from_manifest_only(self): ...
        # первый запуск 3 фото, второй 2 фото → файла 03_* нет, а keep.txt рядом цел
    def test_html_escapes_caption_and_quotes_links(self): ...
        # caption='<script>alert(1)</script>', basename='Для соц сетей 01.jpg'
        # в html нет '<script>', есть '&lt;script&gt;' и 'src="%D0%94...%2001.jpg"'
    def test_report_contains_stats_and_warnings(self): ...
    def test_reserve_block_hidden_when_empty(self): ...
class CostTest(unittest.TestCase):
    def test_estimate_cost(self):
        self.assertAlmostEqual(album_report.estimate_cost("gpt-6-luna", 1000, 1000), 0.0006)
        self.assertIsNone(album_report.estimate_cost("other-model", 1, 1))
```

- [ ] **Step 2: Запустить — падает**

Run: `.venv/bin/python -m unittest tests.test_album_report -v`

- [ ] **Step 3: Реализовать `album_report.py`**

`report.md`: заголовок, таблица `№ | файл | время | сцена | beauty | interest | подпись | причина`, блок статистики и распределения серий, предупреждения. `album.html`: встроенный CSS, сетка карточек с `<img loading="lazy">`, подпись/сцена/время/оценки, подпись «Оценка модели, причина — алгоритм отбора»; никаких внешних ресурсов.

- [ ] **Step 4: Тесты PASS + закоммитить**

Run: `.venv/bin/python -m unittest tests.test_album_report -v`
```bash
git add album_report.py tests/test_album_report.py
git commit -m "feat(album): album outputs with manifest cleanup, report and escaped HTML gallery"
```

---

### Task 4: Оркестрация `album_core.py`

**Files:**
- Create: `album_core.py`
- Test: `tests/test_album_core.py`

**Interfaces:**
- Consumes: `score_photo, dhash64, series_cluster, select_best, VALID_SCENES, VALID_ISSUES` (album_select), `prepare_image_bytes, read_exif_time, call_vlm, resolve_api_key, resolve_base_url, VlmError, FatalVlmError, DEFAULT_MODEL, PROMPT_VERSION` (album_vlm), `write_outputs, estimate_cost` (album_report)
- Produces:
  - `IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp"}`, `DEFAULT_OUTPUT_NAME = "album_picks"`, `CACHE_FILE = "analysis.jsonl"`
  - `collect_album_photos(folder: str, exclude_dirs: list[str] | None = None) -> list[str]` — рекурсивный обход, сортировка путей; исключает файлы под abs-путями `exclude_dirs` и под `<folder>/find_results`
  - `cache_key(path: str, size: int, mtime_ns: int) -> str` — `f"{os.path.abspath(path)}|{size}|{mtime_ns}"`
  - `load_cache(cache_path: str, header: dict) -> dict[str, dict]` — если файла нет или заголовок (`model`, `prompt_version`, `image_size`) не совпал — перезаписать файл строкой `{"_header": header}\n` и вернуть `{}`; иначе прочитать JSONL в dict по `key` (дубликаты — последний выигрывает)
  - `append_cache(cache_path: str, entry: dict) -> None` — дописать строку JSON + `\n`, flush (вызывает только главный поток)
  - `build_album(photos_folder, count=15, output_dir=None, model=DEFAULT_MODEL, base_url=None, api_key=None, workers=6, image_size=768, series_span=120, hash_dist=10, refresh=False, limit=None, analyze_fn=None, progress_callback=None) -> dict`
    - Ошибки: `{"error": code, "message": str}` с кодами `folder_not_found`, `no_photos`, `no_api_key`, `fatal`, `too_many_failures`; успех — dict с `selected, reserve, output_folder, copied, total, analyzed, cached, failed, tokens: {"prompt","completion"}, cost, elapsed, warnings, clusters: dict[int,int], time_range`
    - `analyze_fn(jpeg: bytes, path: str) -> {"analysis": dict, "usage": {"prompt_tokens": int, "completion_tokens": int}}`; по умолчанию — обёртка над `call_vlm(jpeg, api_key=key, base_url=base_url, model=model)`
    - Если `analyze_fn is None` и `api_key is None` → `resolve_api_key()` (при `FatalVlmError` вернуть `{"error": "no_api_key", ...}`); `base_url = base_url or resolve_base_url()`
    - `limit`: если `limit < len(photos)` — выборка с шагом: индексы `[round(i * len(photos) / limit) for i in range(limit)]` (репрезентативно по всей папке)
    - Время: `read_exif_time` → если `None`, `os.stat().st_mtime` и `time_source="mtime"`; `time_reliable = (exif_count / len >= 0.8)`; иначе предупреждение `"у X% фото нет EXIF-времени — штрафы по времени отключены"`
    - Подготовка картинок (decode → jpeg + dhash) может идти в пуле; вызов `analyze_fn` тоже в пуле (`ThreadPoolExecutor(max_workers=workers)`); в главном потоке цикл `as_completed`: дописать успешный результат в кеш только если он не из кеша; суммировать usage; ошибка `VlmError` → `failed += 1`, счётчик подряд-ошибок +1 (успех сбрасывает в 0); `FatalVlmError` или счётчик последовательных ошибок ≥ 10 → отменить оставшиеся futures, записать `warnings`/вернуть `{"error": "fatal"|"too_many_failures", "message": ...}` (кеш уже на диске); progress callback `(done, total)` в главном потоке
    - Кеш-хит: анализ берётся из кеша без вызова `analyze_fn`; `refresh=True` игнорирует кеш (но дописывает новые результаты)
    - После анализа: записи с валидным анализом получают `taken_at`, `dhash`, `score`, `series_id` (из `series_cluster(..., series_span, hash_dist)`), `time_source`; `select_best(..., count=count, time_reliable=time_reliable)`; `write_outputs`; вернуть результат
  - `report_meta` для `write_outputs` заполняет `build_album` (cluster_sizes, tokens, cost, warnings, time_range формат `"%H:%M"` дат, model, output_dir и т.д.)

- [ ] **Step 1: Написать падающие тесты `tests/test_album_core.py`**

Фейковый `analyze_fn` — детерминированная функция от пути/байтов; синтетические jpeg генерируются PIL (разные однотонные/полосатые картинки с EXIF-временем). Тесты:
```python
class CollectTest(unittest.TestCase):
    def test_excludes_output_and_find_results(self): ...
class CacheTest(unittest.TestCase):
    def test_header_mismatch_truncates(self): ...
    def test_append_and_reload(self): ...
class BuildAlbumTest(unittest.TestCase):
    def test_end_to_end_with_fake_analyze_fn(self): ...
        # 6 фото, count=3 → 3 файла 01..03, report.md, album.html, analysis.jsonl, progress вызван
    def test_second_run_uses_cache_no_calls(self): ...       # analyze_fn больше не вызывается
    def test_refresh_reanalyzes(self): ...
    def test_failed_photo_not_cached_and_retried(self): ...
    def test_fatal_flushes_cache(self): ...                  # 5 фото, на 3-м FatalVlmError → error=fatal,
        # в analysis.jsonl 2 записи; повторный запуск берёт 2 из кеша
    def test_circuit_breaker_10_failures(self): ...          # workers=1, 12 фото падают VlmError → too_many_failures
    def test_limit_is_stride_sample(self): ...
    def test_missing_exif_warns_and_disables_time(self): ...
    def test_no_api_key_error_without_analyze_fn(self): ...
    def test_output_inside_photos_folder_not_reanalyzed(self): ...
```

- [ ] **Step 2: Запустить — падает**

Run: `.venv/bin/python -m unittest tests.test_album_core -v`

- [ ] **Step 3: Реализовать `album_core.py`**

Особое внимание: запись кеша — только из главного потока; `analysis.jsonl` открывается в append-режиме после `load_cache` (заголовок уже записан); при `FatalVlmError`/Ctrl-C (`KeyboardInterrupt` → вернуть `{"error": "interrupted", ...}` после отмены futures) кеш не теряется. Ошибки фото не пишутся в кеш. `errors` в результате не нужны, только счётчик `failed`.

- [ ] **Step 4: Тесты PASS + закоммитить**

Run: `.venv/bin/python -m unittest tests.test_album_core -v`
```bash
git add album_core.py tests/test_album_core.py
git commit -m "feat(album): orchestration with incremental cache, concurrency and safety brakes"
```

---

### Task 5: CLI, launcher и интеграционный тест с фейковым сервером

**Files:**
- Create: `album_cli.py`, `run_album.sh`
- Test: `tests/test_album_cli.py`

**Interfaces:**
- Produces: `album_cli.main(argv: list[str] | None = None) -> int` (0 — успех, 1 — ошибка, 2 — ошибка аргументов через `parser.error`)
- Аргументы: `photos` (позиционный, nargs="?"), `--count/-n` int 15, `--output/-o`, `--model` default `gpt-6-luna`, `--workers/-w` int 6, `--image-size` int 768, `--series-span` int 120, `--hash-dist` int 10, `--refresh` store_true, `--limit` int None
- Если `photos` не задан: если `sys.stdin.isatty()` — спросить путь в цикле (как `search_cli._pick_photos_folder`), иначе напечатать «Укажи папку с фотографиями» и вернуть 2
- При ошибке `no_api_key` печатает: `Не задана переменная окружения LLM_PROXY_API_KEY. Запуск: secret exec -- ./run_album.sh <папка>`
- Успех: печатает число выбранных, папку результата, сколько из кеша/новых/ошибок, токены, оценку цены, предупреждения
- `run_album.sh`: по образцу `run_cli.sh`: `cd "$(dirname "$0")"`; если нет `.venv/bin/python` или не импортируется `PIL` — `./setup.sh`; `exec .venv/bin/python album_cli.py "$@"`; `chmod +x`

- [ ] **Step 1: Написать падающие тесты `tests/test_album_cli.py`**

Фейковый HTTP-сервер: `http.server.ThreadingHTTPServer` на `127.0.0.1:0` в daemon-потоке; `do_POST` читает тело, отвечает 200 JSON `{"choices":[{"message":{"content":"{\"scene\":\"people\",\"caption\":\"Люди в зале\",\"beauty\":8,\"interest\":7,\"quality\":\"good\",\"issues\":[]}"}}],"usage":{"prompt_tokens":100,"completion_tokens":20}}`. Тесты:
```python
class CliIntegrationTest(unittest.TestCase):
    def test_end_to_end_against_fake_server(self): ...
        # 4 маленьких jpg с EXIF; env LLM_PROXY_API_KEY="test-key", LLM_PROXY_BASE_URL=http://127.0.0.1:<port>/v1
        # main([str(folder), "-o", str(out), "-n", "2", "-w", "1"]) == 0
        # out/01_...jpg и 02_...jpg, report.md, album.html, analysis.jsonl существуют
    def test_missing_api_key_message(self): ...   # вернуть 1, в stdout есть LLM_PROXY_API_KEY
    def test_missing_folder_returns_error(self): ...
```
(использовать `unittest.mock.patch.dict(os.environ, ...)`; stdout ловить через `contextlib.redirect_stdout`)

- [ ] **Step 2: Запустить — падает**

Run: `.venv/bin/python -m unittest tests.test_album_cli -v`

- [ ] **Step 3: Реализовать `album_cli.py` и `run_album.sh`**

Валидация путей/флагов в CLI, вся логика в `album_core.build_album`; progress-бар через `tqdm` при `sys.stderr.isatty()` (иначе без него). `run_album.sh` — как `run_cli.sh`.

- [ ] **Step 4: Прогнать все тесты + закоммитить**

Run: `.venv/bin/python -m unittest discover -s tests -v`
Expected: OK (все тесты всех модулей).
```bash
chmod +x run_album.sh
git add album_cli.py run_album.sh tests/test_album_cli.py
git commit -m "feat(album): CLI, launcher and fake-server integration test"
```

---

### Task 6: Калибровка порогов на TeamDay, пробный и полный прогон, readme

**Files:**
- Modify: `readme.md` (новый раздел «Подбор лучших фото с мероприятия (Find My Album)»: зачем, запуск `secret exec -- ./run_album.sh "<папка>"`, env-ключ, флаги, выход `album_picks/`, цена, кеш)
- Возможно: `album_select.py` (пороги по итогам калибровки)
- Create: `docs/superpowers/plans/2026-12-20-album-picker-plan.md` (этот план, скопировать в репозиторий)

**Interfaces:**
- Consumes: всё выше

- [ ] **Step 1: Офлайн-калибровка серий на TeamDay (без API)**

Команда (adhoc через `.venv/bin/python - <<'EOF'`): собрать фото из `/mnt/c/Users/a.simkin/Downloads/TeamDay/Для соц сетей/`, для каждого: EXIF-время (fallback mtime), dhash; вывести число серий, распределение размеров, самый большой кластер, для `series_span ∈ {60, 90, 120, 180}`, `hash_dist ∈ {8, 10, 12}`.
Expected: нет серии больше ~10% фото; типичная серия 2–4 кадра. Если 120/10 даёт один огромный кластер — уменьшить дефолты (`--series-span`/`--hash-dist` и дефолты в `album_select.py`), зафиксировать цифры в отчёте задачи.

- [ ] **Step 2: Пробный прогон на реальном API (репрезентативная выборка)**

Run: `secret exec -- ./run_album.sh "/mnt/c/Users/a.simkin/Downloads/TeamDay/Для соц сетей" --limit 12 -n 8 -o "/mnt/c/Users/a.simkin/Downloads/TeamDay/album_sample"`
Expected: exit 0, в `album_sample/` есть 8 фото, `report.md`, `album.html`, `analysis.jsonl` на 12 записей; в отчёте токены и цена; ошибок 0; оценки не все одинаковые. Показать владельцу HTML и попросить глянуть выборку/оценки; при необходимости поправить промпт (`PROMPT_VERSION` поднять до `v2`) и повторить (кеш сбросится из-за версии).

- [ ] **Step 3: Полный прогон 598 фото**

Run: `secret exec -- ./run_album.sh "/mnt/c/Users/a.simkin/Downloads/TeamDay/Для соц сетей" -n 15`
Expected: exit 0, `album_picks/` с 15 фото в хронологическом порядке, `report.md`, `album.html`, `analysis.jsonl`. Проверка приёмки скриптом-однострочником по `analysis.jsonl`/манифесту: нет двух фото из одной серии, ≥4 разных `scene`, разброс времени ≥2 часов, ни в одном окне `span/15` больше 2 кадров, оценка цены ≤ $0.3. Владелец визуально смотрит 3–5 пар из соседних серий и HTML. Повторный запуск без `--refresh` → `cached` равно числу фото, `analyzed == 0`, новых токенов 0.

- [ ] **Step 4: Обновить readme, скопировать план в репозиторий, закоммитить**

Run: `.venv/bin/python -m unittest discover -s tests -v` (OK) и `git status -sb`.
```bash
git add readme.md album_select.py docs/superpowers/plans/2026-12-20-album-picker-plan.md
git commit -m "docs(album): usage guide; calibrate series thresholds on TeamDay"
```
(если пороги менялись — они попадут в этот коммит вместе с тестами, прогнанными после правки)
