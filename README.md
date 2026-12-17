# ДЗ 4. DPO и GRPO на GSM8K

**Антонов Илья**, группа **М05-603**.

Базовая модель — Qwen3.5-0.8B. DPO и GRPO обучаются на адаптерах LoRA. Сравнение использует 160 задач и одинаковый бюджет из 640 сгенерированных решений. Абляция меняет β в DPO с 0,1 до 0,2 и использует готовые пары.

Архивы адаптеров в релизе. [Скачать DPO](https://github.com/huqamp/llm-hw04/releases/download/v1.0/hw04_dpo_adapter.zip) · [Скачать GRPO](https://github.com/huqamp/llm-hw04/releases/download/v1.0/hw04_grpo_adapter.zip)

## Установка

Эксперименты выполнены в Google Colab на Tesla T4 с PyTorch 2.14.1+cu130.

Для полного запуска нужна среда Google Colab с GPU T4 или совместимая Linux-среда с CUDA.

```bash
python -m pip install -r requirements.txt
mkdir -p data
course=https://raw.githubusercontent.com/Dustin-RS/LLM_MIPT/mipt_26f/homeworks/hw04_dpo_grpo
for file in train.jsonl dev.jsonl test_inputs.jsonl; do
  curl -fsSL "$course/data/$file" -o "data/$file"
done
```

## Эксперименты

```bash
python run_experiments.py --data data --output runs --train-examples 160
```

Этапы можно запустить по отдельности.

```bash
python train.py pairs --train data/train.jsonl --examples 160 --output runs/collection
python train.py dpo --collection runs/collection --output runs/dpo --beta 0.1
python train.py grpo --collection runs/collection --output runs/grpo --beta 0
python train.py dpo --collection runs/collection --output runs/dpo_beta02 --beta 0.2
```

## Предсказания

`predict.py` принимает каталог с файлами адаптера или идентификатор на Hugging Face Hub. Для базовой модели используется `none`.

Скачайте оба архива адаптеров по ссылкам выше в текущую папку и распакуйте их.

```bash
mkdir -p runs/dpo/adapter runs/grpo/adapter
unzip hw04_dpo_adapter.zip -d runs/dpo/adapter
unzip hw04_grpo_adapter.zip -d runs/grpo/adapter
```

```bash
python predict.py --adapter none --input data/test_inputs.jsonl --output runs/test_answers_base.jsonl
python predict.py --adapter runs/dpo/adapter --input data/test_inputs.jsonl --output runs/test_answers_dpo.jsonl
python predict.py --adapter runs/grpo/adapter --input data/test_inputs.jsonl --output runs/test_answers_grpo.jsonl
```

Во всех режимах используется один промпт и жадная генерация до 256 новых токенов. Число после `####` извлекает официальный `score.py`.

[Условия задания](https://github.com/Dustin-RS/LLM_MIPT/tree/mipt_26f/homeworks/hw04_dpo_grpo) · [Датасет GSM8K](https://github.com/openai/grade-school-math) · [Лицензия GSM8K](LICENSE-GSM8K) · [Лицензия проверочного скрипта курса](LICENSE-course)
