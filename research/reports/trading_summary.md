# Сводный отчёт по проведённым торговым прогонам

## Методика

- Данные: 15-минутные BTC-свечи.
- Все стратегии: long/cash, позиции формируются на close и применяются только
  со следующей свечи.
- Издержки равны нулю: это проверка сигнала, не реалистичный execution backtest.
- Основной сигнал: Donchian breakout с каналом 96 свечей.
- Regime gate разрешает позицию только в заранее объявленных состояниях карты.

## 1. Validation: сравнение трёх карт режимов

| Карта | Gate | Total return | Sharpe | Max drawdown | Exposure |
| --- | --- | ---: | ---: | ---: | ---: |
| Без карты | — | 14.11% | 0.39 | -39.05% | 54.04% |
| `baseline/h008` | bullish `{1}` | 41.67% | 1.61 | -24.91% | 27.44% |
| `causal_hmm_confirmation/h001` | positive `{0,2}` | 49.63% | 1.59 | -26.05% | 46.33% |
| `state_scorecard/h002` | bullish `{1,3}` | **57.11%** | **1.83** | **-19.09%** | 37.86% |

На validation все три карты отсекают часть неблагоприятных breakout-периодов.
Лучший результат даёт scorecard, но это не является новым выбором модели:
сравнение описательное и выполнено после разработки карт.

## 2. Другие простые стратегии на `state_scorecard/h002` (validation)

| Стратегия | Baseline Sharpe | Gated Sharpe | Вывод |
| --- | ---: | ---: | --- |
| EMA 32/96 | 2.61 | 2.65 | Меньшая просадка при меньшей экспозиции; эффект умеренный. |
| Bollinger 96, 2σ | 0.61 | 0.66 | Total return ниже после gate; убедительной пользы нет. |
| Donchian 96 | 0.39 | **1.83** | Наиболее сильный validation-эффект. |

Режимы не являются универсальным фильтром: их польза зависит от торговой
гипотезы и наиболее заметна в trend-following / breakout контексте.

## 3. Финальный holdout: `state_scorecard/h002` + Donchian 96

| Вариант | Total return | Sharpe | Max drawdown |
| --- | ---: | ---: | ---: |
| Donchian без gate | -6.20% | -0.14 | -23.83% |
| Donchian + bullish scorecard `{1,3}` | -14.17% | -0.43 | -24.22% |

Финальный test не подтвердил validation-улучшение. Regime-gated вариант
уступил baseline и по доходности, и по Sharpe, и по просадке.

## Итоговое заключение

Карты режимов содержат полезный validation-сигнал для breakout-стратегий, но
на текущем единственном финальном holdout этот сигнал не перенёсся. Поэтому:

1. Нельзя заявлять, что `state_scorecard/h002` даёт подтверждённую торговую
   альфу.
2. Можно считать доказанным более узкое свойство: regimes меняют экспозицию и
   способны заметно улучшать risk/return в отдельных рыночных периодах.
3. Следующее исследование должно искать устойчивость по нескольким
   pre-registered walk-forward торговым фолдам, а не выбирать новую карту по
   уже использованному test.

## Артефакты

- [Cross-map validation Donchian metrics](../../Data/experiments/strategy_evaluation/cross_map_validation_donchian96_zero_cost/metrics.csv)
- [Cross-map validation equity curves](../../Data/experiments/strategy_evaluation/cross_map_validation_donchian96_zero_cost/equity_curves.png)
- [Final test-holdout report](../../Data/experiments/strategy_evaluation/state_scorecard_h002_test_holdout/report.md)
- [Initial strategy audit](regime_strategy_utility.md)
