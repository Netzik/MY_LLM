# LLM Pretrain + SFT

Два эксперимента в одном ноутбуке: претрейн декодерного трансформера с нуля на русской классике и SFT-дообучение Qwen2.5-0.5B на инструктивном датасете.

## Pretrain (~150M параметров)

- **Корпус:** 108 романов из `JoannaBy/RussianNovels` (~43M символов после очистки)
- **Токенизатор:** BPE, vocab_size=3000, ByteLevel
- **Архитектура:** LlamaConfig — 16 слоёв, 16 голов внимания (GQA 8 KV-голов), hidden=1024
- **Обучение:** 5 эпох, lr=3e-4, cosine schedule, weight_decay=0.1, effective batch=64, context=512

## SFT (Qwen2.5-0.5B)

- **Датасет:** `d0rj/alpaca-cleaned-ru` (~51k инструкций), chat template Qwen
- **Обучение:** 1 эпоха, lr=7e-5, SFTTrainer из trl

## Стек

`transformers` · `tokenizers` · `trl` · `datasets` · `torch`

## Запуск

Открыть `Kondratev_LLM_2__1 (1).ipynb` в Jupyter и выполнить ячейки последовательно. Требуется GPU с поддержкой bfloat16.
