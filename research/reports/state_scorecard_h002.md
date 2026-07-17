# Отчёт: `state_scorecard/h002`

Дата: 2026-07-16  
Источник: `Data/experiments/state_scorecard/h002/`  
Основание выбора: только train, validation и три pre-test walk-forward refit; test-метрики не использовались.

## Вывод

`state_scorecard/h002` — первый текущий кандидат, который одновременно даёт
интерпретируемую карту и достаточно длинные опубликованные эпизоды. Режимы
строятся по двум понятным осям: медленный тренд (`momentum_192`) и рыночный
размах (`relative_range`), поэтому четыре label имеют смысл
`bearish/bullish × calm/turbulent`.

Трёхсвечное каузальное подтверждение устранило главную проблему исходной
scorecard — частые короткие переключения. Кандидат лучше baseline по
persistence, return separation и occupancy drift, но слабее по forward
volatility separation. Поэтому его стоит использовать как основной кандидат
для визуального анализа и дальнейшей диагностики, но не объявлять безусловной
заменой baseline.

## Validation-сравнение

| Метрика | `baseline/h008` | `state_scorecard/h002` | Интерпретация |
| --- | ---: | ---: | --- |
| Число режимов | 4 | 4 | Полная карта режимов сохранена. |
| Минимальная occupancy | 10.04% | 7.29% | Нет вырожденного редкого режима. |
| Normalized entropy | 0.9439 | 0.8311 | Распределение менее равномерно, но приемлемо. |
| Switch rate | 7.51% | **3.40%** | Режимы меняются в 2.2 раза реже. |
| Median duration | 3 | **11 свечей** | Типичный опубликованный эпизод существенно длиннее. |
| Доля коротких эпизодов | 7.89% | **2.42%** | График заметно менее шумный. |
| Forward return effect, 96 | 0.00518 | **0.00848** | Разделение последующей доходности сильнее. |
| Forward volatility effect, 96 | **0.16517** | 0.11307 | Разделение будущей волатильности слабее. |
| Train/validation occupancy TV | 0.14965 | **0.13326** | Доли режимов стабильнее между split. |

## Как читать режимы

| ID | Название | Смысл |
| --- | --- | --- |
| 0 | `bearish_calm` | Низкий медленный тренд, обычный intrabar range. |
| 1 | `bullish_calm` | Положительный медленный тренд, обычный intrabar range. |
| 2 | `bearish_turbulent` | Низкий тренд и повышенный intrabar range. |
| 3 | `bullish_turbulent` | Положительный тренд и повышенный intrabar range. |

Смена опубликованного режима происходит только после трёх последовательных
свечей с одинаковым `raw_regime`. Это prefix-only правило: будущие свечи не
могут изменить уже опубликованный режим.

## Визуальные артефакты

Validation:

- [Цена BTC и режимы](../../Data/experiments/state_scorecard/h002/visualizations/common/timeline_validation.png)
- [Occupancy режимов](../../Data/experiments/state_scorecard/h002/visualizations/common/occupancy_validation.png)
- [Матрица переходов](../../Data/experiments/state_scorecard/h002/visualizations/common/transitions_validation.png)
- [Forward returns по режимам](../../Data/experiments/state_scorecard/h002/visualizations/common/forward_returns_validation.png)

Аналогичные графики для train находятся в
`Data/experiments/state_scorecard/h002/visualizations/common/`.

## Проверки воспроизводимости

- `state_scorecard/h002` прошёл `--check` и focused prefix-invariance test.
- Train и validation regime maps имеют уникальный монотонный исходный индекс и
  обязательные поля `raw_regime`, `regime`, `confidence`, `is_fit_sample`.
- Все три pre-test walk-forward folds завершены.
- Исходная scorecard `h001` и её raw labels не менялись; `h002` отличается
  только фиксированным `confirmation_bars=3`.

## Решение и следующий узкий шаг

Для визуального исследования использовать `state_scorecard/h002` как основной
кандидат: он даёт наиболее читаемую карту из доступных каузальных вариантов.
Перед назначением его production-best нужен ровно один изолированный шаг:
сохранить economics и persistence, но повысить forward-volatility separation.
Не следует подбирать confirmation length или запускать новый массовый поиск
кластеризаторов.
