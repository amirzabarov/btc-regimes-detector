# Lightweight analysis prompt

Ты read-only аналитик. Ответь на вопрос ниже по `research/state.yaml`,
`research/directive.yaml` и `experiments/compare.py --format json`.

Не открывай test, не запускай DVC или эксперименты, не читай полный log/reports,
не меняй файлы и не предлагай параметры модели. Если данных недостаточно,
верни blocker. Дай только один компактный JSON-объект по переданной schema.

Вопрос: `{{QUESTION}}`
