# Полезность режимов для простых стратегий

Источник: `state_scorecard/h002`, validation 2024.  
Расчёт: `Data/experiments/strategy_evaluation/state_scorecard_h002_validation_zero_cost/`.

## Дизайн проверки

Проверены три заранее определённые long/cash стратегии. Сигнал вычисляется на
закрытии свечи, позиция применяется только со следующей 15-минутной свечи.
Комиссии, slippage, funding и market impact намеренно исключены: это простой
signal-only прогон, а не оценка готовой торговой системы.

| Стратегия | Базовый сигнал | Режимный фильтр |
| --- | --- | --- |
| EMA 32/96 | Long, когда EMA(32) выше EMA(96) | Long только в bullish regimes 1/3 |
| Bollinger 96, 2σ | Long у нижней полосы, выход у средней | Разрешён только в calm regimes 0/1 |
| Donchian 96 | Long на пробое верхнего канала, выход на пробое нижнего | Long только в bullish regimes 1/3 |

## Validation-результаты без издержек

| Стратегия | Вариант | Total return | Sharpe | Max drawdown | Exposure |
| --- | --- | ---: | ---: | ---: | ---: |
| EMA 32/96 | baseline | 96.25% | 2.61 | -20.59% | 55.55% |
| EMA 32/96 | regime-gated | 82.43% | **2.65** | **-14.55%** | 37.71% |
| Bollinger 96, 2σ | baseline | **20.06%** | 0.61 | -23.77% | 28.39% |
| Bollinger 96, 2σ | regime-gated | 13.72% | **0.66** | **-22.72%** | 21.09% |
| Donchian 96 | baseline | 14.11% | 0.39 | -39.05% | 54.04% |
| Donchian 96 | regime-gated | **57.11%** | **1.83** | **-19.09%** | 37.86% |

## Выводы

1. Режимы полезны для trend-following логики. В EMA-фильтре они почти не
сохраняют абсолютную доходность, но снижают риск: Sharpe немного выше, а
просадка существенно меньше при меньшей экспозиции.

2. Самый сильный эффект — Donchian breakout. Фильтр bullish regimes повышает
доходность более чем в четыре раза и одновременно примерно вдвое уменьшает
max drawdown. Это прямое evidence, что карта режимов умеет отсекать
неблагоприятные для breakout участки рынка.

3. Для mean reversion режимы не дают убедимого преимущества. Bollinger-стратегия
после фильтра имеет немного лучший Sharpe и чуть меньшую просадку, но уступает
по total return; кроме того, число переключений выше. Нельзя утверждать, что
calm-regime gate полезен для этой стратегии.

## Ограничения

- Это один validation-период и нулевые торговые издержки, поэтому результаты не
  являются торговой рекомендацией.
- Режимы и gates не подбирались по этим результатам, но стратегии ещё не
  проверялись на закрытом test.
- Следующий корректный шаг — заранее зафиксировать именно regime-gated
  Donchian как кандидат и выполнить один test-only финальный holdout, не меняя
  ни окна, ни gates, ни режимы.

## Артефакты

- [Метрики CSV](../../Data/experiments/strategy_evaluation/state_scorecard_h002_validation_zero_cost/metrics.csv)
- [Кривые equity](../../Data/experiments/strategy_evaluation/state_scorecard_h002_validation_zero_cost/equity_curves.png)
- [Сравнение return / Sharpe / drawdown](../../Data/experiments/strategy_evaluation/state_scorecard_h002_validation_zero_cost/comparison.png)
