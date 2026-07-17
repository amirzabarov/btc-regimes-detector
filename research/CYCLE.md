# Один исследовательский цикл

Выполни один проверяемый шаг и остановись.

1. Прочитай `research/state.yaml`, текущую директиву и только релевантный parent.
   Используй `experiments/compare.py --format json` для validation-чисел.
2. Создай одну hypothesis или один experiment, если вопрос обоснован. Сначала
   выполни `--check`; при новом experiment добавь fit/predict unit test.
3. Запусти runner и проверь manifest, regime maps и validation. `dvc repro`
   нужен только при изменении pipeline/data; test-метрики не читать.
4. Сравни с parent и baseline по balance, persistence, effect sizes и split
   drift. Не выбирай по одному p-value.
5. Обнови `research/state.yaml` и одной компактной записью `research/log.md`.
   Завершённые артефакты неизменяемы.
