# Experiment framework

Эксперимент — это реализация одного подхода в `experiments/<name>/run.py`.
Гипотеза — неизменяемый YAML с конкретной идеей и параметрами в
`experiments/<name>/hypotheses/`.

## Контракт эксперимента

Модуль эксперимента обязан предоставить:

```python
def build_experiment(config: dict, seed: int):
    ...
```

Возвращаемый объект обязан иметь `fit(X_train)` и `predict(X)`. Runner передаёт
в `fit` только train. Preprocessing, которому нужно обучение, находится внутри
этого объекта и также обучается только на train.

Experiment-specific код не загружает датасет, не делит его на split, не пишет
общие артефакты и не вызывает validation.

## Наборы признаков для кластеризации

- `trend_features` — восьмимерный причинный профиль multi-horizon momentum,
  volatility, расстояния до moving average и drawdown. Это основной компактный
  вход для KMeans, GMM, spectral и других distance-based методов.
- `market_structure_features` — свечная геометрия, относительный range, объём,
  число сделок, taker-buy и quote-volume activity. Он проверяет независимую
  ликвидностную/flow-гипотезу и подходит в том числе для DBSCAN/HDBSCAN после
  train-only robust scaling.

Обе группы доступны в hypothesis через `features.groups`. Для новых методов
сначала проверяй одну группу отдельно; объединение групп — отдельная гипотеза,
чтобы не смешивать эффект алгоритма и представления.

## Команды

Проверка гипотезы без обучения:

```bash
conda run -n btc-regimes-detector python experiments/run.py \
  experiments/baseline/hypotheses/h001.yaml --check
```

Запуск:

```bash
conda run -n btc-regimes-detector python experiments/run.py \
  experiments/baseline/hypotheses/h001.yaml
```

Сравнение по validation:

```bash
conda run -n btc-regimes-detector python experiments/compare.py
```

Test закрыт от случайного использования и требует явного флага:

```bash
conda run -n btc-regimes-detector python experiments/compare.py \
  --split test --include-test
```

Визуализации создаются только по запросу:

```bash
conda run -n btc-regimes-detector python experiments/visualize.py \
  --experiment baseline --hypothesis h001 --plots all
```

## Артефакты

Каждая завершённая гипотеза создаёт в
`Data/experiments/<experiment>/<hypothesis>/`:

- `manifest.yaml` — resolved config, provenance и learned state;
- `regimes_train.parquet`, `regimes_validation.parquet`,
  `regimes_test.parquet` — исходные свечи с режимами;
- `validation.json` — единая числовая валидация;
- `report.md` — воспроизводимый человекочитаемый снимок запуска;
- `model.joblib` — сериализованный experiment object, если возможно.

Артефакты гипотезы неизменяемы. Для другой конфигурации создаётся новый ID.
Эквивалентная resolved-конфигурация отклоняется runner независимо от ID.

Общая validation версионируется в `config.yaml`. Сравнение выводит не только
occupancy и persistence, но и balance entropy, долю наблюдений в коротких
эпизодах, forward effect sizes и train/validation occupancy drift. P-value
хранится для статистического контекста, но не используется как единственный
критерий качества гипотезы.

## Визуализации конкретной модели

Необязательный `experiments/<name>/visualize.py` может предоставить:

```python
def render(context) -> list[Path]:
    ...
```

Он пишет только в переданный `context["output_dir"]`. Ошибка или отсутствие
визуализации не изменяет статус числового эксперимента.
