# Transition review prompt

```text
Проведи только review готовности исследования к свободному этапу. Не запускай
новую гипотезу в этом цикле.

Прочитай AGENTS.md, research/brief.yaml, research/PLAN.md,
research/state.yaml, research/CYCLE.md, research/log.md и числовые отчёты всех
завершённых гипотез. Не читай test-метрики. Проверь каждый пункт ворот перехода
из PLAN.md по конкретным evidence, а не по числу запусков.

Устрани противоречия и дубли в established_findings, open_questions и
rejected_directions. Если все ворота пройдены, установи mode: open,
phase: open_research и сформулируй не готовый метод, а наиболее важный пробел в
знаниях. Если хотя бы одно условие не выполнено, установи mode: guided, выбери
ровно один недостающий этап в phase и объясни evidence, которого не хватает.

Добавь краткую запись review в research/log.md, обнови research/state.yaml и
остановись. Не создавай experiment, hypothesis или новые числовые артефакты.
```
