# Генерация статьи цепочкой LangChain

Скрипт принимает тему и пишет статью в Markdown. Запрос проходит четыре звена: каждое получает результат предыдущего.

1. **Анализ.** Из темы выделяются аудитория, тезис, тон, объём и план разделов.
2. **Подбор инструментов.** Выбираются приёмы изложения, типы аргументов и ограничения. Числа, даты и ссылки модель не выдумывает.
3. **Реализация.** По плану и выбранным приёмам пишется полный текст.
4. **Ревью.** Проверяются заголовок, все разделы плана, объём и заглушки. Если есть замечания, текст правится.

Модель вызывается через OpenAI-совместимый прокси GenAPI. Ключ читается из `.env`.

## Установка

Нужен Python 3.10 или новее.

```bash
cd article-chain
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS и Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

## Настройка

```powershell
copy .env.example .env
```

В `.env` заполните `GENAPI_KEY`. При необходимости поменяйте `MODEL`, `TEMPERATURE` и `MAX_TOKENS`.

Файл `.env` указан в `.gitignore` и не попадает в репозиторий.

## Запуск

```powershell
python article.py "Как устроены цепочки запросов в LangChain"
```

Скрипт создаёт `article_<тема>.md` в текущей папке и печатает полный путь к файлу.

Чужой каталог для результата:

```powershell
python article.py "Тема статьи" --out-dir outputs
```

## Пример

В папке уже есть результат такого запуска: `article_как_устроены_цепочки_запросов_в_langchain.md`.

## Публикация на GitHub

Создайте пустой репозиторий на GitHub, без README, затем из этой папки:

```powershell
git init
git add .
git status
git commit -m "Add LangChain article generation chain"
git branch -M main
git remote add origin https://github.com/<пользователь>/<репозиторий>.git
git push -u origin main
```

Перед `git commit` проверьте `git status`: в списке не должно быть `.env`. В коммит входят `article.py`, `README.md`, `requirements.txt`, `.env.example`, `.gitignore` и, если нужно, готовые статьи `article_*.md`.
