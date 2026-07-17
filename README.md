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

Требуется Conda и Python 3.11. Создайте окружение один раз:

```bash
conda env create -f environment.yml
```

Если окружение уже существует и зависимости менялись:

```bash
conda env update -n btc-regimes-detector -f environment.yml --prune
```

Все Python-команды проекта запускаются через это окружение:

```bash
conda run -n btc-regimes-detector python --version
```

## Данные и pipeline

Исходные данные и DVC-артефакты могут быть недоступны в свежем клоне. Если в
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

## Эксперименты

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

## Локальное демо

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

