# Guided research prompt

```text
Выполни ровно один плановый исследовательский цикл в этом проекте.

Прочитай AGENTS.md, research/brief.yaml, research/PLAN.md,
research/state.yaml, research/CYCLE.md и research/log.md. Убедись, что mode
равен guided. Возьми первый pending или in_progress этап из plan_progress и
сформулируй один проверяемый вопрос, который уменьшит именно этот пробел.

Не выбирай метод по привычке и не следуй next_candidate автоматически.
Сопоставь доступные результаты и выбери минимальное контролируемое изменение с
наибольшей ожидаемой информативностью. Конкретный алгоритм свободен, если он
соответствует вопросу, ресурсному бюджету и контрактам проекта.

Выполни один цикл по research/CYCLE.md: максимум одна hypothesis или один
experiment, preregistration до запуска, общая validation, сравнение только по
train/validation, обновление state и log. В plan_progress сохрани evidence и
честный статус этапа. Не открывай test и остановись после одного цикла.
```
