# BTC Regimes Detector

Учебный ML-проект по выделению режимов рынка BTC на 15-минутных OHLCV-данных.
Цель — не предсказать цену, а сравнить несколько способов описать поведение
рынка: ручные правила, скоринговую карту, кластеризацию и скрытые состояния.
Каждая гипотеза использует общий временной split и единый набор метрик, поэтому
результаты можно сопоставлять без подмены критериев.

Итог исследования: интерпретируемые карты режимов получились полезнее
геометрической кластеризации для описания данных. Кластерные методы не нашли
чётко разделённых естественных групп; режимы могут быть полезны как фильтр
риска, но не подтвердили устойчивый торговый альфа-сигнал на holdout.

## Что находится в репозитории

- `src/features/` — воспроизводимые группы признаков;
- `dvc.yaml` — pipeline очистки, расчёта признаков и сборки датасета;
- `experiments/` — реализации методов и неизменяемые YAML-гипотезы;
- `Data/experiments/` — сохранённые карты режимов, validation и отчёты;
- `research/` — план, состояние и журналы исследования;
- `demo/` — независимый локальный Flask-сайт для презентации результатов.

## Быстрый старт

### 1. Setup: клонировать репозиторий, создать окружение и загрузить данные

Требуется Git, Conda и Python 3.11.

```bash
git clone git@github.com:amirzabarov/btc-regimes-detector.git
cd btc-regimes-detector
conda env create -f environment.yml
```

Создайте один раз API token в разделе Kaggle Settings → API → Create New Token
и сохраните скачанный `kaggle.json` в `~/.kaggle/kaggle.json`. Затем скачайте
обязательный исходный CSV:

```bash
mkdir -p Data/Raw
conda run -n btc-regimes-detector kaggle datasets download \
  -d novandraanugrah/bitcoin-historical-datasets-2018-2024 \
  -f btc_15m_data_2018_to_2025.csv \
  -p Data/Raw --unzip
```

Должен появиться файл `Data/Raw/btc_15m_data_2018_to_2025.csv`.

### 2. Воспроизвести pipeline и контрольный эксперимент

```bash
conda run -n btc-regimes-detector dvc repro
conda run -n btc-regimes-detector python experiments/run.py \
  experiments/baseline/hypotheses/h008.yaml --check
conda run -n btc-regimes-detector python experiments/run.py \
  experiments/baseline/hypotheses/h008.yaml
```

`dvc repro` очищает данные, рассчитывает признаки и собирает датасет. Последняя
команда создаёт воспроизводимый baseline-артефакт с картами train/validation/test
и общей validation.

### 3. Запустить демо

```bash
conda run -n btc-regimes-detector python demo/app.py
```

Откройте [http://127.0.0.1:8000](http://127.0.0.1:8000). В репозитории лежат
готовые презентационные assets; для их пересборки после изменения экспериментов
выполните `conda run -n btc-regimes-detector python demo/build_assets.py`.

## Данные и pipeline: детали

Для работы pipeline обязательно нужен исходный CSV со свечами. Он загружается
из Kaggle прямо в ожидаемую папку. Команда загрузки приведена в первом шаге
быстрого старта; итоговый путь всегда один:

```text
Data/Raw/btc_15m_data_2018_to_2025.csv
```

Источник данных: [Bitcoin Historical Datasets 2018–2024 on Kaggle](https://www.kaggle.com/datasets/novandraanugrah/bitcoin-historical-datasets-2018-2024/data?select=btc_15m_data_2018_to_2025.csv).
CSV намеренно исключён из Git из-за размера и лицензионного происхождения
данных. Без него `dvc repro`, пересборка feature-групп и новые эксперименты не
запустятся.

Производные DVC-артефакты также могут быть недоступны в свежем клоне. Если в
проекте настроен DVC remote, восстановите их командой:

```bash
conda run -n btc-regimes-detector dvc pull
```

Полностью воспроизвести feature pipeline:

```bash
conda run -n btc-regimes-detector dvc repro
conda run -n btc-regimes-detector dvc dag
```

Pipeline очищает raw-свечи, рассчитывает feature-группы и создаёт итоговый
датасет. После изменения `dvc.yaml` или feature-кода проверяйте, что DVC
успешно пересобрал артефакты; `dvc.lock` не редактируется вручную.

## Эксперименты: детали

Эксперимент — это метод в `experiments/<method>/run.py`, а hypothesis —
конкретная конфигурация в `experiments/<method>/hypotheses/<id>.yaml`.
Гипотезы и их артефакты не изменяются после завершения: для нового параметра
создаётся новый YAML.

Проверить конфигурацию без запуска:

```bash
conda run -n btc-regimes-detector python experiments/run.py \
  experiments/baseline/hypotheses/h008.yaml --check
```

Запустить hypothesis:

```bash
conda run -n btc-regimes-detector python experiments/run.py \
  experiments/baseline/hypotheses/h008.yaml
```

Сравнить завершённые методы по validation:

```bash
conda run -n btc-regimes-detector python experiments/compare.py
```

Подробный контракт экспериментов — в [experiments/README.md](experiments/README.md).

## Локальное демо: детали

Демо — отдельный презентационный слой. Оно читает только сохранённые артефакты
из `Data/experiments/`, не запускает обучение, не меняет DVC и не перезаписывает
результаты исследования.

### 1. Собрать презентационные assets

Запускайте после обновления сохранённых experiment-артефактов или изменения
`demo/build_assets.py`:

```bash
conda run -n btc-regimes-detector python demo/build_assets.py
```

Команда создаёт только производные файлы в `demo/static/generated/`:

- `demo_data.json` — данные для интерактивных карт и таблиц;
- `validation_comparison.png` — баланс режимов и минимальная occupancy;
- `trading_audit.png` — return, Sharpe и drawdown стратегий.

UMAP в демо строится исключительно как визуальная проекция сохранённых
наблюдений. Методы выделения режимов при этом не переобучаются.

### 2. Запустить Flask

```bash
conda run -n btc-regimes-detector python demo/app.py
```

Откройте в браузере [http://127.0.0.1:8000](http://127.0.0.1:8000).
Сервер намеренно слушает только локальный интерфейс `127.0.0.1`.

Если порт занят:

```bash
conda run -n btc-regimes-detector python demo/app.py --port 8765
```

Тогда откройте `http://127.0.0.1:8765`. Для быстрой проверки доступности:

```bash
curl http://127.0.0.1:8000/health
```

Если API сообщает, что assets отсутствуют, сначала выполните шаг сборки выше.
При изменении шаблонов или CSS обычно достаточно перезагрузить страницу; после
изменения данных или генератора assets повторите `demo/build_assets.py`.

### 3. Проверить демо

```bash
conda run -n btc-regimes-detector python -m unittest demo.tests.test_demo -v
```

## Важные ограничения

- Это учебное исследование, а не торговая система и не инвестиционная рекомендация.
- Validation, holdout и forward-метрики имеют разные роли: holdout не следует
  использовать для подбора гипотез.
- Карты режимов не доказывают предсказуемую доходность стратегии.
