# BTC Regimes Detector — инструкции для агентов

## Назначение проекта

Это исследовательский Python-проект для детекции рыночных режимов на основе
15-минутных BTC OHLCV-данных. Основа проекта — воспроизводимый DVC pipeline для
признаков и единый экспериментальный слой для последовательной проверки
гипотез. Любой подход сравнивается через одну общую валидацию.

## Среда и основные команды

- Conda environment: `btc-regimes-detector`.
- Python: 3.11.
- Локальные пакеты находятся в `src/`; пакет установлен в editable mode.
- Запускай Python-команды через:
  `conda run -n btc-regimes-detector python ...`.
- Воспроизводи весь pipeline через:
  `conda run -n btc-regimes-detector dvc repro`.
- Проверяй граф через:
  `conda run -n btc-regimes-detector dvc dag`.
- После изменений pipeline всегда запускай `dvc repro` и проверяй созданные
  parquet-файлы чтением через pandas.

Зависимости описаны в `environment.yml`. Перед добавлением новой зависимости
проверь, нет ли её уже в окружении.

## Структура проекта

- `config.yaml` — пути и канонические названия колонок.
- `src/core/config.py` — загрузка YAML-конфига и Python-константы.
- `src/core/loader.py` — loaders для raw, feature-групп и собранного датасета.
- `src/core/validation.py` — статистическая валидация полученных режимов.
- `src/datasets/clean_raw.py` — очистка source raw с аудируемым отчётом.
- `src/features/` — один скрипт на одну группу признаков.
- `src/datasets/validate_indices.py` — строгая проверка индексов feature-файлов.
- `src/datasets/merge.py` — объединение raw и feature-файлов по индексу.
- `Data/Raw/` — исходные данные.
- `Data/cleaned/` — очищенный raw и JSON-отчёт очистки.
- `Data/features/` — отдельные parquet-файлы групп признаков.
- `Data/datasets/` — собранные датасеты.
- `experiments/` — runner, сравнение, визуализация и реализации экспериментов.
- `Data/experiments/` — неизменяемые числовые артефакты гипотез.
- `Data/orchestration/` — runtime-журналы запусков Codex CLI.
- `research/` — цель, план, состояние, prompts и CLI-оркестрация исследования.
- `dvc.yaml` и `dvc.lock` — pipeline и зафиксированное состояние артефактов.
- `1_knn.ipynb` — текущий исследовательский notebook.

## Конфигурация

Все общие пути и названия колонок определяй в `config.yaml`. Не хардкодь
названия колонок в новых feature-скриптах, если они уже доступны через
`core.config`.

В `src/core/config.py`:

- `RAW_COLUMN_NAMES` и `FEATURE_COLUMN_NAMES` — словари для именованного
  доступа к колонкам;
- `SOURCE_RAW_COLUMNS` — все колонки source CSV, включая `Ignore`;
- `RAW_COLUMNS` и `FEATURE_COLUMNS` — колонки очищенного raw и фич;
- `OHLCV_COLUMNS` — `Open`, `High`, `Low`, `Close`, `Volume`;
- `SOURCE_RAW_15M_FILE` — путь к неизменяемому source CSV;
- `RAW_15M_FILE` и `DATASET_15M_FILE` — пути к очищенному raw и датасету;
- `FEATURES_DIR` и `DATASETS_DIR` — директории артефактов.

При добавлении новых фич добавляй их канонические имена в
`columns.features` внутри `config.yaml`.

## Очистка raw

Stage `clean_raw` стоит перед всеми feature-расчётами и создаёт:

- `Data/cleaned/btc_cleaned_15m.parquet`;
- `Data/cleaned/raw_cleaning_15m.json` с индексами и причинами удалений.

Очистка сохраняет исходный индекс и порядок оставшихся строк. Она удаляет
строки без валидного `Open time`, сбрасывает колонку `Ignore` и разрешает
дублированные timestamp только при однозначном выборе по непрерывности `Close`
между ближайшими недублированными свечами. Если один кандидат не находится
внутри допустимого continuity ratio, а остальные не являются явными
аномалиями, stage завершается с ошибкой и ничего не угадывает.

В текущем source CSV удаляются индексы `17757` и `17759` с ложной ценовой
последовательностью около 108k на timestamp `2018-07-07 06:00/06:15`, а также
последний индекс `295916` без timestamp. После очистки временные метки уникальны
и монотонны. Все downstream stages используют только очищенный raw.

## Правила feature pipeline

Каждая группа признаков должна иметь:

1. отдельный скрипт в `src/features/`;
2. отдельную stage в `dvc.yaml`;
3. отдельный parquet в `Data/features/`;
4. имя файла с суффиксом исходного timeframe.

Для текущих данных суффикс равен `15m`. Пример:
`basic_features_15m.parquet`. Timeframe указывается явно для конкретной stage,
а не хранится как глобальная Python-переменная.

Команды `cmd` в `dvc.yaml` оформляй многострочно через YAML folded block `>-`.
Все DVC stages запускай через conda environment проекта.

Не добавляй `config.yaml` и `src/core/config.py` в `deps`: конфиги часто
меняются. `config.yaml` подключён в `dvc.yaml` через верхнеуровневый `vars`,
что не является stage dependency.

Для feature-расчётов обязательно:

- сортировать вход по времени;
- сохранять исходный индекс и количество строк;
- индекс выходного feature-набора должен строго соответствовать индексу
  оригинального raw DataFrame: те же значения индекса, та же длина, тот же
  порядок и уникальность; нельзя делать `reset_index`, удалять строки или
  создавать новый независимый индекс;
- сохранять индекс при записи parquet (`index=True`);
- не удалять и не заполнять `NaN`;
- не масштабировать фичи внутри feature stage;
- не использовать будущие значения;
- возвращать только колонки своей feature-группы.

## Текущая группа basic_features

Скрипт: `src/features/basic_features.py`.

Выход: `Data/features/basic_features_15m.parquet`.

Колонки:

- `return_1`, `return_16`, `return_96`;
- `volatility_16`, `volatility_96`;
- `range`;
- `ma_distance_32`, `ma_distance_96`;
- `volume_zscore_96`;
- `drawdown_96`.

Фичи причинные: используются только текущие и прошлые значения. Начальные
`NaN`, возникающие из-за `shift` и rolling windows, являются ожидаемыми.

## Сборка датасета

Stage `validate_feature_indices` выполняется перед merge и через `Index.equals`
проверяет точное равенство индекса каждого feature-файла индексу raw, включая
значения, длину и порядок. При несовпадении pipeline должна завершаться с
ошибкой. Stage не создаёт отчёт; после успешной проверки она создаёт только
технический marker `Data/datasets/.indices_valid_15m`, необходимый для
выражения зависимости между stages в DVC.

Stage `merge_dataset` зависит от отчёта валидации, очищенного raw-файла и всех
parquet-файлов с фичами. Сейчас она объединяет raw и
`basic_features_15m.parquet`, создавая `Data/datasets/dataset_15m.parquet`.

`src/datasets/merge.py` принимает список файлов через `--inputs`, читает CSV
или parquet и объединяет их по существующему индексу. Скрипт должен сохранять
число строк и индекс, отклонять несовпадающие индексы и дублирующиеся колонки.
Равенство индексов raw и каждого feature-файла является обязательным
контрактом pipeline, а не исправляется внутри merge stage.

Когда появляется новая feature-группа, добавь её output одновременно:

- в `--features` и `deps` stage `validate_feature_indices`;
- в `--inputs` stage `merge_dataset`;
- в `deps` stage `merge_dataset`.

## Loaders

Используй loaders из `core.loader`, а не повторяй чтение файлов в notebooks:

```python
from core.loader import (
    read_dataset_15m,
    read_features_15m,
    read_raw_15m,
    read_source_raw_15m,
)

raw = read_raw_15m()
source_raw = read_source_raw_15m()
basic = read_features_15m("basic_features")
dataset = read_dataset_15m()

# Опционально загружай только нужные колонки.
prices = read_raw_15m(["Close", "Open"])
returns = read_features_15m("basic_features", ["return_1", "return_96"])
```

`read_raw_15m()` читает очищенный parquet, используемый pipeline;
`read_source_raw_15m()` предназначен только для аудита исходного CSV.
`read_features_15m(group_name)` ищет файл по шаблону
`Data/features/{group_name}_15m.parquet`. Все loaders по умолчанию читают все
колонки; необязательный аргумент `columns` ограничивает чтение указанным
списком и сохраняет его порядок.

## Валидация режимов

`core.validation.validate_regimes` принимает последовательный OHLCV DataFrame
с колонкой режима и возвращает словарь со следующими разделами:

- общая информация и качество временного индекса;
- occupancy, entropy и effective number of regimes;
- persistence, квантили длительности и доля коротких эпизодов;
- матрицы переходов, self-transition и transition entropy;
- стабильность occupancy по четырём последовательным блокам;
- текущая рыночная статистика, Kruskal–Wallis и epsilon-squared effect size;
- forward validation, separation и effect size для заданных горизонтов.

`core.validation.compare_regime_validations` сравнивает два split и считает
occupancy drift, Jensen–Shannon divergence, persistence drift, разницу матриц
переходов и изменение effect size. Runner сохраняет `train_vs_validation` и
`train_vs_test`, но автоматическое исследование использует только первое.

Не делай вывод о полезности режима только по p-value: на текущем объёме данных
он часто близок к нулю даже при слабом эффекте. Для выбора гипотез сопоставляй
effect size, экономическую величину separation, persistence и split drift.

Forward-метрики разрешены только для оценки режимов и никогда не должны
использоваться как признаки модели.

## Эксперименты и гипотезы

- Один experiment соответствует одному алгоритму и находится в
  `experiments/<name>/run.py`.
- Experiment предоставляет `build_experiment(config, seed)`, а возвращаемый
  объект — методы `fit(X_train)` и `predict(X)`.
- Одна hypothesis — один YAML в `experiments/<name>/hypotheses/`.
- Изменение параметров означает новую hypothesis; завершённые гипотезы не
  изменяются и их артефакты не перезаписываются.
- Центральный `experiments/run.py` единолично загружает данные, выбирает фичи,
  строит временные split, вызывает общую validation и сохраняет артефакты.
- Preprocessing, которому нужен `fit`, реализуется внутри experiment object и
  обучается только на train.
- Каждый split сохраняется как исходные свечи плюс `raw_regime`, `regime`,
  `confidence` и `is_fit_sample`; исходный индекс обязателен.
- По умолчанию сравнивай гипотезы по validation. Не используй test для выбора
  параметров или следующего направления исследования.

Основные команды:

```text
conda run -n btc-regimes-detector python experiments/run.py <hypothesis.yaml> --check
conda run -n btc-regimes-detector python experiments/run.py <hypothesis.yaml>
conda run -n btc-regimes-detector python experiments/compare.py
```

Визуализации являются необязательным post-processing и создаются только через
`experiments/visualize.py`. Они не влияют на manifest или validation гипотезы.

## Автономный исследовательский цикл

При запросе на развитие исследования сначала прочитай `research/brief.yaml`,
`research/PLAN.md`, `research/state.yaml` и `research/CYCLE.md`. Поле `mode` в
state определяет режим работы: в `guided` закрывай первый незавершённый пробел
плана, `transition_review` используй только для проверки готовности к
свободному поиску, а в `open` выбирай направление по ожидаемой
информативности накопленных результатов. План не назначает конкретный метод.

Один запуск Codex выполняет не более одной новой hypothesis или одного нового
experiment. После выполнения обнови state и log, затем остановись. Если нового
обоснованного шага нет, зафиксируй blocker вместо случайного перебора
параметров. `next_candidate` из state всегда перепроверяй: это предложение, а
не обязательная команда.

## Оркестрация через Codex CLI

При явном запросе на оркестрированную исследовательскую сессию прочитай
`research/ORCHESTRATION.md`. Главный агент является оркестратором и может
последовательно запустить несколько независимых worker-агентов через
`research/worker_cli.py`. Каждый worker по-прежнему выполняет ровно один цикл
из `research/CYCLE.md`; worker запрещено запускать Codex CLI или делегировать
следующий цикл самому себе.

После каждого worker оркестратор обязан прочитать структурированный результат,
`research/state.yaml`, новую запись `research/log.md` и validation-сводку без
test. Только после этого он обновляет `research/directive.yaml` для следующей
итерации. Направления должны закрывать актуальные пробелы и не повторять одну
ось подряд без явной причины. Статический безусловный цикл запусков запрещён.

CLI запускается в `workspace-write`, без интерактивных approvals, commit/push,
web search и доступа к test-метрикам. Runtime-логи сохраняются в
`Data/orchestration/` и не являются результатами гипотез.

## Текущий DVC-граф

```text
clean_raw -> basic_features
clean_raw + basic_features -> validate_feature_indices
clean_raw + basic_features + index marker -> merge_dataset
```

После успешного `dvc repro` ожидаются:

- `Data/cleaned/btc_cleaned_15m.parquet`: 295914 строк, 11 колонок;
- `Data/cleaned/raw_cleaning_15m.json`: аудит 3 удалённых строк;
- `Data/features/basic_features_15m.parquet`: 295914 строк, 10 колонок;
- `Data/datasets/.indices_valid_15m`: marker успешной проверки индексов;
- `Data/datasets/dataset_15m.parquet`: 295914 строк, 21 колонка
  (11 cleaned raw + 10 features).

Размеры выше описывают текущий raw-файл. Не хардкодь их в коде: используй как
проверку текущего состояния, а при замене исходных данных обнови этот документ.

## Рабочие принципы для будущих агентов

- Перед изменениями изучи `config.yaml`, `dvc.yaml` и затрагиваемые скрипты.
- Сохраняй существующую архитектуру: отдельный артефакт на feature-группу и
  отдельная финальная stage объединения.
- Не редактируй `dvc.lock` вручную после изменения pipeline; обновляй его через
  `dvc repro`.
- Не коммить и не отправляй данные или DVC cache без явного запроса.
- Не изменяй notebook без прямого запроса пользователя.
- Избегай скрытого look-ahead bias. Любая новая feature должна быть причинной,
  если пользователь явно не обозначил её как validation-only.
- Делай узкие изменения, проверяй количество строк, индекс, порядок колонок и
  повторный `dvc repro`.
