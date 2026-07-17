# Research log

Хронологический журнал автономных исследовательских циклов. Числовым
источником истины остаются manifests и `validation.json` в `Data/experiments`.

## Cycle 30 — strategy_evaluation/cross_map_validation_donchian96_zero_cost

- Действие: standalone evaluator расширен только validation-only cross-map
  режимом для фиксированного Donchian(96). Выполнены ровно baseline и declared
  gate на существующих causal validation maps: baseline/h008 `{1}`;
  causal_hmm_confirmation/h001 `{0,2}` (positive-trend labels по train state
  means); state_scorecard/h002 `{1,3}`. Изменений regimes, hypotheses, DVC или
  зависимостей нет. Focused unit tests прошли; output manifest перечисляет
  только три `regimes_validation.parquet`, equity-файлы имеют 35 136 свечей,
  нулевую первую position, точный one-candle shift и total cost 0.0.
- Validation evidence only, не selection и не замена consumed final holdout:
  общий ungated Donchian baseline равен 14.11% total return, Sharpe 0.3868,
  max drawdown -39.05%. Declared gates дают соответственно 41.67%/1.6055/
  -24.91% (baseline), 49.63%/1.5855/-26.05% (causal HMM) и
  57.11%/1.8323/-19.09% (scorecard). Zero-cost turnover различается сильно:
  1094, 380 и 152; результат не подтверждает исполнимое или универсальное
  превосходство. Compact report/charts и six shifted equity series сохранены в
  `Data/experiments/strategy_evaluation/cross_map_validation_donchian96_zero_cost/`.

## Cycle 29 — strategy_evaluation/state_scorecard_h002_test_holdout

- Действие: по явной авторизации выполнена единственная final-holdout оценка
  только двух заранее зафиксированных zero-cost Donchian(96) long/cash variants
  на `state_scorecard/h002/regimes_test.parquet`: baseline и bullish gate 1/3.
  Evaluator теперь требует явный `--include-test`, который записан в manifest;
  test output содержит только Donchian variants и отдельный fixed-validation
  reference. Focused unit tests прошли. Обе equity series имеют 50 974 свечи,
  первую held position 0, exact one-candle `target_position` shift и total cost
  0.0; test maps/regimes/model/parameters не изменялись.
- Final-holdout evidence (только descriptive, не tuning и не new selection):
  Donchian baseline total return/Sharpe/max drawdown равны
  -6.20%/-0.1437/-23.83%, а bullish-gated variant —
  -14.17%/-0.4254/-24.22%. Это не воспроизводит fixed zero-cost validation
  result (14.11%/0.3868/-39.05% baseline; 57.11%/1.8323/-19.09% gated).
  Report и manifest в
  `Data/experiments/strategy_evaluation/state_scorecard_h002_test_holdout/`
  явно фиксируют статус final holdout; current best и любые конфигурации не
  менялись.

## Cycle 1 — baseline/h001

- Действие: создан и выполнен первый experiment с ручными правилами.
- Изменяемый фактор: начальная точка исследования, parent отсутствует.
- Validation: 35 136 свечей, 4 режима, минимальная occupancy 10.0%, switch
  rate 7.5%, normalized entropy 0.944, общая median duration 3 свечи и 7.9%
  наблюдений в коротких эпизодах.
- Forward validation: high-volatility режим имеет максимальную среднюю
  forward volatility на горизонте 96 (0.0381); effect size равен 0.165. Для
  forward return effect size значительно слабее — 0.005.
- Train/validation occupancy total variation: 0.150.
- Вывод: гипотеза поддержана как интерпретируемый baseline, но persistence
  направленных режимов остаётся слабым местом.
- Следующий вопрос: какая часть ограничений baseline вызвана представлением
  данных, а какая — самим принципом назначения режимов?

## Cycle 2 — baseline/h002

- Действие: проверено причинное представление тренда `ma_distance_96` вместо
  `return_96`; parent — `baseline/h001`, прочие правила, split и seed неизменны.
- Validation: 4 режима, min occupancy 10.0%; switch rate вырос с 0.0753 до
  0.0842, доля наблюдений в коротких эпизодах — с 0.0792 до 0.0892, а средние
  длительности bullish/bearish снизились с 15.74/13.95 до 13.60/12.73 свечи.
- Forward validation: return effect size на горизонте 96 снизился с 0.00521 до
  0.00481 и mean separation — с 0.00652 до 0.00536; volatility effect size
  вырос с 0.1651 до 0.1817. Occupancy drift не изменился и равен 0.1500.
- Вывод: гипотеза улучшения отклонена; representation sensitivity закрыта
  свидетельством, что эта замена не устраняет слабые места ручных правил.
- Следующий вопрос: даст ли принцип назначения, отличный от независимых ручных
  порогов, лучший компромисс persistence, устойчивости occupancy и разделения?

## Cycle 3 — kmeans/h001

- Действие: создан joint-centroid experiment на стандартизированных train-only
  `return_96` и `volatility_96`; parent — `baseline/h001`, число режимов равно 4.
- Validation: switch rate снизился 0.0753→0.0364, short-run observation share
  0.0792→0.0361, max temporal occupancy TV 0.0761→0.0538 и occupancy drift
  0.1500→0.0600. Однако остались только 3 режима, max occupancy вырос до 76.2%,
  entropy упала 0.944→0.641, return/volatility effect — до 0.00294/0.0898.
- Причина: 97 train-наблюдений образовали отдельный кластер вокруг
  volatility≈0.569; он отсутствует на validation. Исходный train содержит две
  пары дублированных timestamp с несовместимыми ценами около 6.6k и 108k.
- Вывод: преимущества alternative assignment по persistence подтверждены, но
  текущий кандидат отклонён из-за коллапса balance/separation и чувствительности
  к загрязнению; этап alternative assignment закрыт сравнением механизмов.
- Следующий вопрос: какой data-quality contract корректно устраняет или
  изолирует несогласованные свечи и сохраняются ли после него прежние выводы?

## Cycle 4 — baseline/h003

- Действие: на очищенном dataset воспроизведены правила `baseline/h001` как
  новая неизменяемая гипотеза; parent — `baseline/h001`, model params, feature
  selection, split, preprocessing и seed не менялись.
- Изменяемый фактор: только dataset fingerprint — SHA-256 изменился с
  `77b69acd...` на `f185d6ed...` после удаления двух несовместимых train-свечей
  и последней строки без timestamp. DVC-граф воспроизводим, parquet-контракт
  295914 строк и точное равенство индексов raw/features/dataset подтверждены.
- Validation: четыре режима, min occupancy 10.04%, entropy 0.94391, switch rate
  0.07514, median duration 3 свечи, short-run observation share 0.07886 и max
  temporal occupancy TV 0.07599. Из 35136 labels относительно h001 изменились 15.
- Forward validation: return effect/separation на горизонте 96 равны
  0.00518/0.00650, volatility effect/separation — 0.16517/0.01663;
  train/validation occupancy TV снизилась с 0.15005 до 0.14965.
- Вывод: все критерии аудита выполнены. Очистка устранила data-quality defect,
  но не объясняет слабую persistence или occupancy drift ручного baseline;
  `baseline/h003` становится сопоставимой отправной точкой на текущем dataset.
- Закрытый вопрос: ключевые train/validation-выводы h001 сохраняются после
  очистки. Следующий пробел roadmap — причинный компромисс temporal stability:
  persistence против occupancy drift и forward separation.

## Cycle 5 — causal_confirmation/h001

- Действие: создан и выполнен causal temporal experiment; parent —
  `baseline/h003`. Неизменные train-only raw-пороги дополнены единственным
  фактором: новый режим публикуется после двух последовательных одинаковых
  raw-назначений, состояние сбрасывается на границе split.
- Causality и контракт: prefix-invariance и fit/predict tests пройдены; raw
  labels полностью совпадают с parent на train/validation. Все три regime maps
  имеют уникальные индексы, монотонное время и не содержат NaN в regime/OHLCV.
- Validation: четыре режима, min occupancy 10.04%, entropy 0.94387; switch rate
  снизился 0.07514→0.04030 (-46.36%), short-run observation share
  0.07886→0.03222 (-59.15%), median duration выросла 3→9 свечей.
- Forward validation: return effect/separation на горизонте 96 равны
  0.00522/0.00642, volatility effect/separation — 0.16274/0.01643. Это
  сохраняет 100.83%/98.53% effect size parent.
- Split stability: occupancy TV выросла 0.14965→0.150014. Изменение мало
  (+0.000367), но preregistered cap 0.150 формально пропущен на 0.000014;
  transition-probability MAE при этом снизилась на 34.59%.
- Вывод: причинный temporal-механизм поддержан как новый validation-best по
  главному компромиссу persistence и рыночной различимости, хотя один строгий
  occupancy-критерий буквально не выполнен. Этап temporal stability закрыт
  интерпретируемым trade-off; следующий этап roadmap — robustness найденного
  преимущества к одному разумному возмущению допущений без чтения test.

## Cycle 6 — kmeans/h002

- Действие: точно воспроизведён `kmeans/h001` на cleaned dataset; parent —
  `kmeans/h001`. Features, preprocessing, split, fit, model params и seed
  программно подтверждены как идентичные; единственный научный фактор — SHA-256
  dataset `77b69acd...`→`f185d6ed...`.
- Контракт: DVC-граф up to date; raw/features/dataset содержат 295914 строк с
  точным равенством индексов. Все три regime maps имеют уникальный индекс,
  монотонное время и не содержат NaN в regime/OHLCV; KMeans unit test пройден.
- Validation balance: четвёртый label появился, но критерий occupancy ≥5% не
  выполнен: доли равны 75.57%, 15.90%, 8.21% и 0.32%, entropy снизилась с
  0.64114 у h001 до 0.52481. Практический balance-collapse сохранился.
- Persistence: switch rate/short-run share улучшились с 0.03637/0.03615 у h001
  до 0.02974/0.02949; против baseline/h003 они ниже на 60.41%/62.61%. Median
  duration равна 4 свечам против 3 у baseline/h003 и 9 у confirmation/h001.
- Forward validation и drift: return/volatility effect size выросли с
  0.00294/0.08984 у h001 до 0.01197/0.16809 и превышают baseline/h003
  0.00518/0.16517. Occupancy TV равна 0.13788 против 0.14965 у baseline/h003 и
  0.15001 у causal_confirmation/h001, но transition MAE хуже: 0.00826 против
  0.00251/0.00164.
- Вывод: загрязнение объясняло буквальное отсутствие четвёртого validation
  label и слабые effect sizes h001, но не доминирование одного centroid-региона.
  KMeans/h002 отклонён как текущий кандидат из-за крайне слабого balance;
  causal_confirmation/h001 остаётся validation-best. Robustness check остаётся
  `in_progress`, поскольку устойчивость текущего best ещё не проверена.
- Закрытый вопрос: cleaned train не устраняет практический KMeans-collapse.
  Следующий пробел — одно заранее обоснованное близкое возмущение причинного
  temporal-допущения causal confirmation без чтения test.

## Cycle 7 — gmm/h001

- Действие: создан и выполнен `gmm/h001`: четыре full-covariance Gaussian
  Mixture компоненты на полной causal группе `trend_features`; StandardScaler
  обучен только на train. Unit test и `--check` пройдены; train/validation maps
  имеют уникальные индексы, монотонное время и нулевые NaN в regime/confidence.
- Validation balance и stability: четыре режима, min occupancy 3.82%, normalized
  entropy 0.87712 и train/validation occupancy TV 0.10456. Это существенно
  лучше KMeans/h002 (0.32%, 0.52481, 0.13788), но preregistered порог 5%
  не достигнут.
- Persistence: относительно baseline/h003 switch rate ухудшился
  0.07514→0.08097, short-run observation share 0.07886→0.09384 и median
  duration 3→2. Forward return/volatility effect sizes равны 0.00593/0.16062,
  то есть выше return baseline 0.00518 и 97.25% volatility baseline 0.16517.
- Вывод: probabilistic elliptical assignment снимает большую часть centroid
  balance-collapse и улучшает occupancy drift, но не является текущим кандидатом
  из-за min occupancy и persistence. `causal_confirmation/h001` остаётся
  validation-best; следующий корректный вопрос — robustness его temporal
  допущения без чтения test.

## Cycle 8 — gmm/h002 (blocked)

- Действие: создана `gmm/h002` с единственным intended scientific change
  `covariance_type: diag`; `--check` прошёл. Первый runner output затем выявил
  дефект реализации: `experiments/gmm/run.py` жёстко передавал `full`, поэтому
  manifest h002 зафиксировал `covariance_type: full` и validation-числа в точности
  совпали с h001 (min occupancy 3.82%, entropy 0.87712, switch rate 0.08097,
  occupancy TV 0.10456). Это не является diagonal evidence.
- Исправление/контракт: параметр `covariance_type` теперь передаётся в
  `GaussianMixture`; targeted unit test с `diag` прошёл и подтверждает
  `model_.covariance_type == "diag"`. Повторный `--check` h002 также прошёл.
- Blocker: runner корректно отказался перезаписать уже созданные immutable
  artifacts `Data/experiments/gmm/h002`. Новая hypothesis запрещена данной
  директивой, поэтому фактический diagonal запуск не произведён и test
  validation не читалась. Нужна следующая явная директива оркестратора на
  отдельную immutable hypothesis при тех же h001-параметрах, кроме `diag`.

## Cycle 9 — gmm/h003

- Действие: создана и выполнена immutable `gmm/h003` с parent `gmm/h001`;
  единственное model-изменение — `covariance_type: diag`. Подтверждены
  train-only StandardScaler, восемь `trend_features`, split, четыре компоненты
  и seed 42; manifest записал фактический learned covariance `diag`. Targeted
  GMM/duplicate-integrity unit tests и `--check` пройдены; train/validation maps
  имеют уникальные монотонные индексы и нулевые NaN в regime/confidence.
- Контракт immutability: `gmm/h002` не изменялся и его validation не
  интерпретировалась. Duplicate guard теперь не считает эквивалентом manifest,
  где заявленный covariance_type расходится с learned state, что позволило
  измерить новую immutable h003 без перезаписи ошибочного full artifact.
- Validation balance/persistence: четыре режима; min occupancy 4.45% против
  3.82% у full-GMM/h001, но ниже критерия 5%. Entropy слегка снизилась
  0.87712→0.87601; switch rate ухудшился 0.08097→0.08274, short-run share
  улучшилась 0.09384→0.09156, но обе persistence-метрики хуже baseline/h003
  (0.07514/0.07886).
- Forward/drift: return/volatility effect size равны 0.00624/0.19253 против
  0.00593/0.16062 у h001; occupancy TV 0.10533 практически равна h001
  0.10456 и лучше baseline 0.14965. Diagonal covariance не устраняет ни
  minimum-occupancy, ни persistence ограничение, поэтому GMM направление не
  становится текущим кандидатом; test-метрики не читались.

## Cycle 10 — causal_confirmation/h002 (blocked)

- Действие: создана и выполнена immutable `causal_confirmation/h002` с parent
  `causal_confirmation/h001`; единственное фактическое config-изменение —
  `confirmation_bars: 2→3`. Контракт остальных raw-правил, features, split,
  preprocessing, train-only fit и seed 42 проверен программно; `--check`
  прошёл. Manifest фиксирует causal confirmation 3, а train/validation maps
  содержат требуемые regime-поля и уникальные монотонные индексы.
- Blocker: h002 записал текущий dataset SHA-256 `e55c1154...`, но immutable
  h001 и baseline/h003 записали `f185d6ed...`; `dvc status` сообщает, что
  текущий graph up to date. Поэтому validation h002 нельзя честно сопоставить
  с parent/control для вывода о temporal robustness, и никакие его
  validation-метрики не интерпретировались.
- Вывод: robustness check остаётся заблокированным до выяснения fingerprint
  mismatch и явной директивы на сопоставимый control; test-разделы validation
  не читались.

## Cycle 11 — baseline/h004

- Действие: создан и выполнен один immutable baseline control `baseline/h004`;
  его scientific configuration в точности повторяет `baseline/h003` (десять
  basic features, no scaler, split, full train fit, квантильные правила, seed
  42). `--check` прошёл. Manifest фиксирует current dataset SHA-256
  `e55c1154...`; train (209708) и validation (35136) maps имеют уникальные
  монотонные индексы и все обязательные regime-поля.
- Validation-only comparison с `causal_confirmation/h002` теперь совместимо
  (общий compatibility id `d3d881f2fd6e`): h002 снижает switch rate
  0.07514→0.02932 и short-run observation share 0.07886→0.01366, увеличивая
  median duration 3→16; оба сохраняют четыре режима с min occupancy около
  10.0%.
- Ограничение/вывод: h002 не выбран как новый best без transition review:
  train/validation occupancy TV равно 0.150236 и формально превышает cap
  0.150, а forward-volatility effect снижается 0.16517→0.15972 (return effect
  растёт 0.00518→0.00524). Test-метрики не читались.

## Cycle 12 — birch/h001

- Действие: создан и выполнен один новый `birch/h001` на восьми causal
  `market_structure_features`: train-only StandardScaler, BIRCH CF-tree с
  консервативным `threshold: 0.5`, `branching_factor: 50` и fixed four-regime
  global clustering. Focused fit/predict contract test и `--check` прошли;
  manifest complete, а train/validation maps имеют required regime-поля и
  уникальные монотонные индексы.
- Validation-only результат: четыре labels формально присутствуют, но BIRCH
  схлопнулся — max/min occupancy 94.50%/0.034%, entropy 0.17201. Persistence
  не является улучшением: switch rate 0.07366 лишь немного ниже baseline/h004
  0.07514, median duration 2 против 3, short-run share 0.07810 против 0.07886.
- Forward/drift: train/validation occupancy TV 0.01855 лучше control 0.14965,
  но это следствие однорежимного collapse; forward return/volatility effect
  sizes 0.00085/0.01987 намного ниже baseline/h004 0.00518/0.16517. BIRCH
  отвергнут; test-метрики не читались.

## Cycle 13 — transition review (baseline/h004 vs causal_confirmation/h002)

- Решение по совместимому validation-only сравнению (общий compatibility id
  `d3d881f2fd6e`): `causal_confirmation/h002` не становится current best, но
  остаётся условно перспективным для одного фиксированного boundary-robustness
  check; подбор `confirmation_bars` запрещён. Balance сохранён: четыре режима,
  min occupancy 10.08% и entropy 0.94426 против 10.04%/0.94391 у control.
- Persistence существенно лучше: switch rate 0.07514→0.02932, median duration
  3→16, short-run share 7.89%→1.37%. Forward-return effect немного вырос
  (0.00518→0.00524), но volatility effect снизился (0.16517→0.15972), а
  train/validation occupancy TV 0.150236 формально не проходит
  preregistered cap 0.150000 (control: 0.149647). Следующий и единственный
  temporal шаг должен оставить h002 неизменным и проверить этот guardrail на
  заранее заданном хронологическом сдвиге split boundary. Test-метрики не
  читались; артефакты, hypotheses, experiment, pipeline и data не изменялись.

## Cycle 14 — causal_confirmation/h003 (fixed boundary robustness)

- Действие: создана и выполнена единственная immutable `causal_confirmation/h003`
  с parent `h002`; raw-правила, десять basic features, no scaler, full train fit,
  квантильные параметры, `confirmation_bars: 3` и seed 42 сохранены. Изменена
  только заранее заданная train boundary `2023-12-31 23:59:59` →
  `2023-09-30 23:59:59`; validation end сохранён. `--check` прошёл; manifest
  complete, а train/validation maps (200876/43968 строк) имеют уникальные
  монотонные индексы и обязательные regime-поля.
- Validation-only boundary comparison с h002: balance сохраняется (4 режима,
  min occupancy 10.08%→8.37%, entropy 0.94426→0.92523), как и persistence
  (switch rate 0.02932→0.02966, median duration 16→17, short-run share
  1.37%→1.34%). Но forward return/volatility effect sizes падают
  0.00524/0.15972→0.00340/0.14044, а train/validation occupancy TV растёт
  0.150236→0.167214, ещё сильнее превышая cap 0.150000.
- Вывод: h002 не переживает единственный preregistered boundary check и не
  становится current best; дальнейший подбор confirmation length запрещён.
  Test-метрики не читались; pipeline, source data и DVC outputs не изменялись.

## Cycle 15 — baseline/h005 (current-dataset ma-distance representation control)

- Действие: создана и выполнена ровно одна immutable `baseline/h005` с parent
  `baseline/h004`. Она воспроизводит scientific configuration `baseline/h002`
  на current merged dataset SHA-256 `e55c1154...`: десять basic features,
  no scaler, split, full train fit, volatility/quantile parameters и seed 42
  сохранены; единственное изменение относительно h004 —
  `direction_feature: return_96` → `ma_distance_96`. `--check` прошёл;
  manifest complete, а train/validation maps (209708/35136 строк) имеют
  уникальные монотонные индексы и обязательные regime-поля.
- Validation-only comparison с h004 (общий compatibility id `d3d881f2fd6e`):
  balance сохранён (4 режима, min occupancy 10.04%, entropy
  0.94391→0.94343), но persistence хуже: switch rate 0.07514→0.08430,
  median duration остаётся 3, short-run share 7.89%→8.90%. Forward-return
  effect снижается 0.00518→0.00477, forward-volatility effect растёт
  0.16517→0.18198; train/validation occupancy TV идентичен 0.149647.
- Вывод: старый отрицательный вывод о `ma_distance_96` воспроизведён на
  current dataset — рост volatility effect не компенсирует ухудшение
  persistence и return separation, поэтому h004 остаётся current best.
  Test-метрики не читались; pipeline, source data и DVC outputs не изменялись.

## Cycle 16 — dbscan/h001

- Действие: создан и выполнен ровно один новый `dbscan/h001` на восьми causal
  `trend_features`: train-only `StandardScaler`, fixed `min_samples: 20` и
  `epsilon: 0.60` (чуть выше fitted 75-го перцентиля 20-neighbor distance,
  ~0.574). Out-of-sample assignment детерминированно использует только
  ближайший train core sample в epsilon; отдельный noise label `-1` сохранён.
  Focused fit/predict/noise contract test и `--check` прошли; manifest complete,
  а train/validation maps (209612/35136) имеют уникальные монотонные индексы и
  обязательные regime-поля.
- Validation-only результат: четыре labels формально присутствуют, но это
  density-collapse — max/min occupancy 93.80%/0.0085%, entropy 0.16877.
  Persistence выглядит низкой (switch rate 0.02100, median duration 3,
  short-run share 2.22%), однако не компенсирует баланс.
- Forward/drift: return effect 0.00515 близок к baseline/h004 0.00518, но
  volatility effect 0.09385 ниже preregistered 80%-порога 0.13214; occupancy
  TV 0.11250 ниже control 0.14965. DBSCAN/h001 отвергнут как current candidate;
  test-метрики не читались, pipeline/data/DVC outputs не изменялись.

## Cycle 17 — baseline/h006 (post-flow immutable control)

- Действие: создана и выполнена ровно одна immutable `baseline/h006` с parent
  `baseline/h004`. Она в точности сохраняет scientific configuration h004:
  десять `basic_features`, no scaler, split, full train fit, manual-rule
  параметры и seed 42; новые flow columns не выбраны. `--check` прошёл;
  manifest complete фиксирует current dataset SHA-256 `fa064d98...` и
  configuration fingerprint `a33cdb79...`. Train/validation maps
  (209708/35136 строк) имеют уникальные монотонные индексы и обязательные поля.
- Validation-only: четыре режима, min occupancy 10.04%, switch rate 0.07514,
  median duration 3, short-run share 7.89%, forward return/volatility effects
  0.00518/0.16517 и train/validation occupancy TV 0.14965. New walk-forward
  summary complete: три expanding chronological pre-test refits с 96-candle
  gap, train rows 139628/174668/209708 и four-regime validation folds.
- Вывод: h006 становится current immutable control для последующих stateful и
  flow-aware hypotheses; старые dataset fingerprints численно не сравнивались.
  Test-метрики не читались; старые artifacts, source data и DVC outputs не
  изменялись.

## Cycle 18 — baseline/h007 (validation-protocol-v3 immutable control)

- Действие: создана и выполнена ровно одна immutable `baseline/h007` с parent
  `baseline/h006`. Scientific configuration h006 сохранена: те же десять
  `basic_features`, no scaler, split, full train fit, manual-rule параметры и
  seed 42. `--check` прошёл; train/validation maps имеют 209708/35136 строк,
  уникальные монотонные индексы и обязательные regime-поля.
- Validation-only comparison с h006 идентичен: 4 режима, min occupancy 10.04%,
  switch rate 0.07514, short-run share 7.89%, forward return/volatility effects
  0.00518/0.16517 и train/validation occupancy TV 0.14965. Это control, а не
  отдельная scientific model; test-метрики не читались.
- Проверка протокола выявила artifact-contract gap: `manifest.yaml` h007
  фиксирует `validation_version: 3`, но не содержит `walk_forward` summary.
  `validation.json` содержит complete три pre-test expanding folds с gap 96 и
  train rows 139628/174668/209708. Поскольку h007 immutable, не исправлять и
  не перезаписывать его; следующему циклу нужно сначала исправить serialization
  manifest и лишь затем создать новый control.

## Cycle 19 — baseline/h008 (validation-protocol-v4 immutable control)

- Действие: создана и выполнена ровно одна immutable `baseline/h008` с parent
  `baseline/h007`. Она в точности сохраняет scientific configuration h007:
  десять `basic_features`, no scaler, split, full train fit, manual-rule
  параметры и seed 42. `--check` прошёл; train/validation maps имеют
  209708/35136 строк, уникальные монотонные индексы и обязательные regime-поля.
- Validation-only comparison с h007 идентичен: 4 режима, min occupancy 10.04%,
  switch rate 0.07514, short-run share 7.89%, forward return/volatility effects
  0.00518/0.16517 и train/validation occupancy TV 0.14965. Это protocol repair
  control, а не отдельная scientific model; test-метрики не читались.
- Контракт исправлен: `manifest.yaml` h008 фиксирует `validation_version: 4` и
  содержит summary `walk_forward`, в точности равный `validation.json`: три
  complete pre-test expanding folds с gap 96 и train rows
  139628/174668/209708. `baseline/h008` становится совместимым v4 control для
  первого multivariate HMM; pipeline, source data и DVC outputs не изменялись.

## Cycle 20 — hmm/h001 (blocked)

- Проверка исполнимости директивы: в целевом окружении
  `btc-regimes-detector` импорт `hmmlearn` недоступен (`find_spec` вернул
  `None`), хотя пакет указан в `environment.yml`. Директива требует именно
  `hmmlearn.GaussianHMM`, а правила цикла запрещают добавлять зависимости;
  поэтому новый experiment/hypothesis, unit-тесты, `--check` и run не
  создавались. `baseline/h008` — актуальный v4 control, тогда как ссылка
  директивы на h006 устарела. Test-метрики, DVC/data/source и завершённые
  артефакты не читались и не изменялись.

## Cycle 21 — hmm/h001 (stateful transition model)

- Действие: создан один новый experiment `hmm` и immutable `hmm/h001` с parent
  `baseline/h008`: `hmmlearn.GaussianHMM` с четырьмя diagonal states, fixed
  `n_iter=200`, `tol=0.001`, seed 42 и 13 causal `trend_features+flow_features`.
  `RobustScaler` fit только на train; labels canonicalized по train volatility,
  затем direction. Manifest сохраняет reordered transition matrix и convergence
  (`converged=true`, 65 iterations). Для 14 internal non-finite flow rows
  добавлен явно декларируемый `drop_nonfinite` input policy без feature/scaler
  fitting; pipeline/data/source не менялись.
- Проверка: два focused HMM/unit tests и `--check` прошли. Train/validation maps
  имеют 209025/35136 строк, уникальные индексы, обязательные regime/raw_regime/
  confidence/is_fit_sample поля и finite confidence в [0,1].
- Validation-only против h008: HMM имеет 4 режима, min occupancy 5.61%, entropy
  0.89991, switch rate 2.52% (control 7.51%), median duration 21 (3), short-run
  share 1.02% (7.89%), forward return/volatility effects 0.00594/0.20384
  (0.00518/0.16517) и occupancy TV 0.11672 (0.14965). Все validation thresholds
  h001 пройдены.
- Pre-test walk-forward: все 3 folds дали 4 labels и persistence gain, но fold 2
  остаётся imbalance (min occupancy 3.10% против 3.52% h008); следовательно
  HMM пока не снимает middle-refit balance instability и не заменяет control
  как robust current best. Test-метрики не читались.

## Cycle 22 — hmm/h002 (flow-feature ablation)

- Действие: создана и выполнена ровно одна immutable `hmm/h002` с parent
  `hmm/h001`. Единственное scientific change — selection
  `trend_features` вместо `trend_features+flow_features` (8 вместо 13 causal
  columns); GaussianHMM diagonal (4 states, n_iter=200, tol=0.001), RobustScaler
  train-only, `drop_nonfinite`, split, seed 42 и validation protocol v4
  сохранены. `--check` прошёл; train/validation maps содержат 209612/35136
  строк с уникальными монотонными индексами, обязательными полями и finite
  confidence в [0,1].
- Validation-only comparison с h001: сохранены 4 режима и близкий balance
  (min occupancy 5.62% против 5.61%; entropy 0.90131 против 0.89991). H002
  улучшает persistence (switch rate 0.02519→0.02365, median duration 21→23,
  short-run share 1.02%→0.85%) и forward-return effect
  0.00594→0.00601, но forward-volatility effect снижается
  0.20384→0.19626, а train/validation occupancy TV растёт
  0.116720→0.117243.
- Pre-test walk-forward complete: каждый из трёх expanding refits с gap 96
  дал 4 regimes. Minimum occupancy folds h001→h002:
  10.594%→10.285%, 3.096%→3.062%, 5.622%→5.631%; removal flow features не
  исправляет middle-refit imbalance и немного его ухудшает. Поэтому h002 не
  заменяет h001 как stateful candidate. Test-метрики не читались; pipeline,
  source data и DVC outputs не изменялись.

## Cycle 23 — regime_dynamics_features (causal feature layer)

- Действие: добавлена отдельная DVC stage `regime_dynamics_features` и parquet
  `Data/features/regime_dynamics_features_15m.parquet` с шестью canonical
  columns: 16/96 volatility ratio и acceleration, 16/96 signed-flow change,
  volume/trade activity ratios и 384-candle downside semivolatility. Все
  расчёты сортируют только по timestamp, используют текущие/прошлые свечи,
  возвращают исходный index/order и не заполняют пропуски. Stage подключена к
  строгой index validation и merge; новая merged schema содержит 48 колонок.
- Проверка: focused causality/index tests и полный unittest discovery прошли
  (26 tests); `dvc repro`, `dvc dag` и `dvc status` прошли. Новый parquet имеет
  295914 строк × 6 колонок, index точно равен cleaned raw и уникален. NaN не
  заполнены: warm-up counts 95/96/384, а signed-flow change имеет 299 внутренних
  NaN после warm-up из-за 14 zero-volume candles. Hypothesis/model runner и
  test-метрики не запускались и не читались.

## Cycle 24 — hmm/h003 (regime-dynamics representation extension)

- Действие: создана и выполнена ровно одна immutable `hmm/h003` с parent
  `hmm/h001`. Единственное scientific change — добавление шести causal
  `regime_dynamics_features` к прежним `trend_features+flow_features` (19
  columns вместо 13); split, four-state diagonal GaussianHMM (`n_iter=200`,
  `tol=0.001`), seed 42, `RobustScaler` fit только на train и
  `drop_nonfinite` сохранены. `--check` прошёл; complete manifest и три
  regime maps созданы, walk-forward complete с тремя pre-test expanding folds
  и gap 96. Test-метрики не читались.
- Validation-only: h003 сохраняет 4 режима и min occupancy 5.54%, но ухудшает
  h001 по switch rate 0.02519→0.03202 и train/validation occupancy TV
  0.11672→0.14011. Short-run share снижается 1.02%→0.79%, однако forward
  return/volatility effect sizes снижаются 0.00594/0.20384→0.00509/0.19239.
  Все thresholds относительно baseline/h008 формально пройдены, но это не
  улучшение h001.
- Pre-test walk-forward: все три folds дали по 4 regimes, но min occupancy
  h001→h003 составляет 10.594%→9.041%, 3.096%→2.897%,
  5.622%→5.554%; switch rate вырос во всех folds. Следовательно, transition
  context features не устраняют rare middle-fold state и не заменяют h001;
  pipeline/source/DVC и завершённые artifacts не изменялись.

## Cycle 25 — causal_hmm_confirmation/h001 (forward-only HMM repair)

- Действие: создана и выполнена одна immutable `causal_hmm_confirmation/h001`
  с parent `hmm/h001`. Она повторяет 13 trend+flow features, four-state diagonal
  GaussianHMM, `n_iter=200`, seed 42 и RobustScaler, fit только на train, но
  заменяет Viterbi на online normalized forward filter and argmax. `raw_regime`
  содержит этот forward-only label; `regime` применяет фиксированное
  two-candle prefix-only confirmation. Focused unit tests подтвердили
  prefix-invariance raw/confirmed labels и train-only scaler; `--check`
  прошёл. Complete manifest явно records no Viterbi/no smoothing/no future
  observations; train/validation maps имеют raw_regime, confidence и
  is_fit_sample; три pre-test walk-forward folds complete. Test validation не
  читалась.
- Validation-only: в h001 4 regimes, min occupancy 5.95%, entropy 0.90505,
  forward return/volatility effects 0.00580/0.19496. Но относительно hmm/h001
  switch rate ухудшается 0.02519→0.03185, median duration 21→15, short-run
  share 1.02%→2.06%, а train/validation occupancy TV 0.11672→0.11835.
  Следовательно, реализация исправляет causality contract, но по заданной
  validation не заменяет hmm/h001; comparison с baseline/h008 также выполнено
  только на validation.

## Cycle 26 — causal_jump_model/h001 (fixed online switching cost)

- Действие: создан отдельный `causal_jump_model/h001` с parent `hmm/h001`.
  Он fit-ит только train KMeans centroids на тех же 13 `trend_features`+
  `flow_features` с train-only `RobustScaler`, четырьмя states и seed 42. Для
  каждой свечи greedy online rule минимизирует squared distance до centroid
  плюс единственный заранее declared switching penalty 1.0 при смене прошлого
  emitted state; dynamic programming, Viterbi и future observations запрещены.
  Focused unit test подтвердил prefix invariance, train-only preprocessing и
  output contract; `--check` прошёл. Manifest records penalty, 13 scaler
  coordinates, 4 centroids и online policy; train/validation maps имеют
  209025/35136 строк с уникальными монотонными индексами, mandatory columns и
  no NaN in regime/confidence. Все три pre-test walk-forward folds complete;
  test-метрики не читались.
- Validation-only comparison с `baseline/h008`, `hmm/h001` и
  `causal_hmm_confirmation/h001`: формально сохранены 4 regimes, но min
  occupancy 4.48% и entropy 0.75766 не проходят criteria. Relative hmm/h001,
  switch rate растёт 0.02519→0.36827, median duration падает 21→2, short-run
  share 1.02%→57.92%, а forward return/volatility effects падают
  0.00594/0.20384→0.00373/0.07901. Train/validation occupancy TV ниже
  (0.09795 против 0.11672), но не компенсирует balance, persistence и
  separation failures. Fixed penalty не подбирался после результата;
  candidate отклонён и не меняет current best.

## Cycle 27 — state_scorecard/h001 (interpretable robust hysteresis)

- Действие: создан отдельный `state_scorecard/h001` без pipeline changes. Он
  использует только existing `trend_features` и `market_structure_features`, а
  economic axes — slow `momentum_192` and `relative_range`. Train-only median/IQR
  calibration и заранее фиксированные entry/exit z thresholds 0.50/0.25
  публикуют четыре named states: bearish/bullish × calm/turbulent. State reset
  per predict split; no future observations or rolling centering. Focused unit
  test подтвердил raw/published prefix invariance и train-only fit; `--check`
  прошёл. Train/validation maps имеют 209612/35136 rows, unique monotonic index,
  mandatory fields и bounded finite confidence; all three pre-test walk-forward
  folds complete. Test metrics не читались.
- Validation-only comparison с `baseline/h008` и `causal_hmm_confirmation/h001`:
  scorecard сохраняет 4 states, min occupancy 8.55%, entropy 0.86018, forward
  return effect 0.00778 и occupancy TV 0.12835 (ниже baseline 0.14965), но не
  проходит persistence/volatility tradeoff: switch rate 0.13334, median duration
  2 and short-run share 16.29% против baseline 0.07514/3/7.89%; forward-volatility
  effect 0.10842 ниже baseline 0.16517 и causal HMM 0.19496. Fixed thresholds не
  подбирались после результата; candidate не меняет current best.

## Cycle 28 — state_scorecard/h002 (fixed three-candle confirmation)

- Действие: создана ровно одна immutable `state_scorecard/h002` с parent
  `state_scorecard/h001`. Features, data policy, split, train-only median/IQR
  calibration, named labels and hysteresis thresholds 0.50/0.25 сохранены.
  Единственный scientific change: published regime ждёт ровно три consecutive
  causal hysteresis-state assignments; `raw_regime` остаётся direct raw
  scorecard assignment, confirmation reset per predict split. Focused unit test
  подтвердил prefix invariance; `--check` прошёл. Complete manifest records
  `confirmation_bars=3`, causal input, reset policy and no future observations;
  train/validation maps have unique monotonic indices, no regime/raw NaN, and
  raw labels exactly match h001. Все три pre-test walk-forward folds complete;
  test metrics не читались.
- Validation-only comparison with h001 and baseline/h008: h002 сохраняет 4
  states (min occupancy 7.29%, entropy 0.83107) and reduces fragmentation
  strongly: switch rate 0.13334→0.03401, median duration 2→11, short-run share
  16.29%→2.42%. Forward-return effect rises 0.00778→0.00848 and forward-volatility
  effect 0.10842→0.11307, but the latter remains below baseline 0.16517.
  Train/validation occupancy TV rises 0.12835→0.13326 and max occupancy
  41.78%→43.31%; fixed confirmation was not tuned after validation. The
  confirmation repairs the isolated persistence failure but does not replace
  baseline/h008 as current best because volatility separation remains weak.

## Cycle 29 — strategy_evaluation/state_scorecard_h002_validation

- Действие: реализован standalone reproducible validation-only audit для
  `state_scorecard/h002/regimes_validation.parquet`; train/test maps и
  test-метрики не открывались. Ровно шесть заранее заданных long/cash variants
  оценены с 5 bps на one-way turnover: EMA(32/96), Bollinger(96,2) и
  Donchian(96), каждый baseline и regime-gated. Signals возникают на close,
  `target_position` сдвигается на одну свечу в `position`; все equity parquet
  содержат signal/target/held position, turnover, cost, net return и equity.
  Сохранены шесть daily/equity artifacts, compact metrics CSV/Parquet, two
  charts and Markdown report in
  `Data/experiments/strategy_evaluation/state_scorecard_h002_validation/`.
  Focused unit test для shifted position, turnover and cost прошёл.
- Validation-only evidence: bullish gate 1/3 снижает EMA volatility
  36.78%→31.01%, drawdown -23.92%→-17.66% и повышает Sharpe 1.6696→1.9670
  (total return 61.56%→61.15%); для Donchian total return 3.20%→45.61%,
  Sharpe 0.0877→1.4631 и drawdown -42.37%→-21.19%. Напротив, calm gate 0/1
  ухудшает Bollinger: total return 0.17%→-18.66%, Sharpe 0.0053→-0.8917 и
  turnover 362→670. Это conditional strategy-specific evidence, не подбор
  параметров, не общий verdict regime quality и не изменение current best.
