# Research worker prompt

Ты worker-агент. Выполни один цикл и остановись. Не запускай `codex` и не
создавай подагентов. Не отправляй assistant-сообщений до завершения работы:
единственное сообщение должно быть финальным JSON после обновления state/log.

## Контекст запуска

- Session: `{{SESSION_ID}}`
- Iteration: `{{ITERATION}}`

## Директива оркестратора

```yaml
{{DIRECTIVE}}
```

## Порядок работы

1. Инструкции `AGENTS.md` уже применены. Прочитай `research/state.yaml` и эту
   директиву. Затем открой только конкретный parent hypothesis/manifest/validation,
   нужный для решения. Не листай весь репозиторий, все hypotheses или общий
   runner; для чисел используй `compare.py` по validation.
2. Не перечитывай `PLAN.md`, `brief.yaml`, весь `log.md`, все reports или все
   manifests, если они не нужны для конкретной директивы. Запускай `dvc repro`
   только при изменении pipeline/data либо если DVC status требует проверки.
3. Выполни один цикл по `research/CYCLE.md`: максимум одна hypothesis или один
   experiment. Если директива устарела или небезопасна, зафиксируй blocker.
4. Используй только train/validation. Test regime maps создаёт runner, но
   test-раздел validation читать нельзя.
5. Обнови `research/state.yaml` и `research/log.md`. Не изменяй
   `research/directive.yaml`: следующую директиву формирует оркестратор.
6. При новой реализации ориентируйся на ближайший аналог и его unit test, а не
   на полное чтение всех experiment modules. Не делай commit/push, не добавляй внешние зависимости и не создавай
   визуализации без необходимости для поставленного вопроса.

В финале верни только один компактный объект по JSON Schema. Evidence — до
четырёх числовых или технических фактов; `next_axis` — одна следующая ось.
