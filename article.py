# pip install -r requirements.txt
# Запуск из этой папки:
#   python article.py "Как устроены цепочки запросов в LangChain"
# Ключ и адрес API: файл .env рядом со скриптом (см. .env.example).
#   GENAPI_KEY, GENAPI_BASE_URL, MODEL, TEMPERATURE, MAX_TOKENS
#
# Цепочка из 4 звеньев. Каждое звено получает результат предыдущего.
# 1. analysis_chain — разбирает тему: аудитория, тезис, тон, план разделов.
# 2. tools_chain — подбирает приёмы изложения, типы аргументов и ограничения.
# 3. write_chain — пишет полный текст статьи в Markdown.
# 4. review_chain — проверяет план, объём и заглушки и при замечаниях правит текст.

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from openai import OpenAI

load_dotenv()

logger = logging.getLogger("article_chain")


def setup_logger() -> None:
    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )


def _require(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(
            f"Не задана переменная окружения {name}. "
            f"Скопируйте .env.example → .env и заполните ключи."
        )
    return value


def _lc_to_openai_messages(messages: List[BaseMessage]) -> List[Dict[str, str]]:
    role_map = {
        SystemMessage: "system",
        HumanMessage: "user",
        AIMessage: "assistant",
    }
    converted: List[Dict[str, str]] = []
    for message in messages:
        role = "user"
        for cls, mapped in role_map.items():
            if isinstance(message, cls):
                role = mapped
                break
        content = message.content
        if not isinstance(content, str):
            content = str(content)
        converted.append({"role": role, "content": content})
    return converted


def _message_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text") or ""))
            else:
                text = getattr(item, "text", None)
                parts.append(text if isinstance(text, str) else str(item))
        return "".join(parts)
    return str(content)


def get_llm() -> RunnableLambda:
    """Runnable: Chat Completions через OpenAI-клиент и прокси GenAPI из .env."""
    api_key = _require("GENAPI_KEY")
    base_url = os.getenv("GENAPI_BASE_URL", "https://proxy.gen-api.ru/v1").strip()
    model = os.getenv("MODEL", "gpt-4o-mini").strip()
    try:
        temperature = float(os.getenv("TEMPERATURE", "0.4"))
    except ValueError:
        temperature = 0.4
    try:
        max_tokens = int(os.getenv("MAX_TOKENS", "8000"))
    except ValueError:
        max_tokens = 8000

    client = OpenAI(api_key=api_key, base_url=base_url, timeout=180.0)
    logger.info(
        "LLM model=%s base_url=%s temperature=%s max_tokens=%s",
        model,
        base_url,
        temperature,
        max_tokens,
    )

    def _invoke(messages_or_value: Any) -> str:
        if hasattr(messages_or_value, "to_messages"):
            lc_messages = messages_or_value.to_messages()
        else:
            lc_messages = messages_or_value
        if not isinstance(lc_messages, list):
            raise TypeError("Ожидался список сообщений LangChain")
        oa_messages = _lc_to_openai_messages(lc_messages)
        try:
            response = client.chat.completions.create(
                model=model,
                messages=oa_messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except Exception as exc:
            if "temperature" not in str(exc).lower():
                raise
            response = client.chat.completions.create(
                model=model,
                messages=oa_messages,
                max_tokens=max_tokens,
            )
        if not response.choices or response.choices[0].message is None:
            return ""
        return _message_text(response.choices[0].message.content)

    return RunnableLambda(_invoke)


def build_analysis_chain(llm: RunnableLambda):
    """Звено 1: тема -> план статьи."""
    system = (
        "You are an editor. Analyze the article request and return a JSON object "
        "with keys: "
        "title (specific article title), "
        "language (ru or en, match the user's language), "
        "audience (who the article is for), "
        "goal (what the reader should understand), "
        "thesis (one sentence), "
        "tone (short description), "
        "target_words (integer from 600 to 1200), "
        "sections (list of 4 to 6 heading strings, first is an introduction "
        "and last is a conclusion; headings without markdown marks). "
        "Return ONLY valid JSON. No markdown, no code fences, no comments."
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system),
            ("human", "Article request:\n{task}"),
        ]
    )
    return prompt | llm | StrOutputParser()


def build_tools_chain(llm: RunnableLambda):
    """Звено 2: план -> приёмы, аргументы и ограничения."""
    system = (
        "You are an editor choosing how to write an article. "
        "Given the brief JSON, return a JSON object with keys: "
        "format (always markdown), "
        "devices (list of writing techniques, for example a hook, examples, "
        "subheadings, a clear ending), "
        "evidence (list of argument types that fit the topic: definitions, "
        "comparisons, step-by-step explanations, short scenarios; "
        "do not invent studies or statistics), "
        "constraints (list of rules; always include: do not invent numbers, "
        "dates, citations or URLs; do not leave placeholders), "
        "notes (short rationale). "
        "Return ONLY valid JSON. No markdown, no code fences, no comments."
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system),
            (
                "human",
                "Article request:\n{task}\n\nBrief JSON:\n{brief_json}",
            ),
        ]
    )
    return prompt | llm | StrOutputParser()


def build_write_chain(llm: RunnableLambda):
    """Звено 3: план и приёмы -> полный текст."""
    system = (
        "You are a writer. Write one complete article in Markdown. "
        "Reply with the article only. No explanations. No code fences. "
        "Use the language from the brief. "
        "Start with a level-1 heading equal to the title. "
        "Then a level-2 heading for every section, using the section titles exactly. "
        "Cover every section with real prose. "
        "Follow the selected devices, evidence types and constraints. "
        "Do not invent statistics, citations or links. "
        "Do not use TODO, TBD or placeholder phrases. "
        "Reach the target word count. "
        "The last section must close the thesis, not add a new topic."
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system),
            (
                "human",
                "Article request:\n{task}\n\nBrief JSON:\n{brief_json}\n\n"
                "Selected tools JSON:\n{tools_json}\n\n"
                "Write the full article now.",
            ),
        ]
    )
    return prompt | llm | StrOutputParser()


def build_review_chain(llm: RunnableLambda):
    """Звено 4: правит статью по списку замечаний."""
    system = (
        "You are an editor. You receive a Markdown article and a list of issues. "
        "Return ONLY the corrected full article in Markdown. "
        "No explanations. No code fences. "
        "Keep the language, the title and every section heading from the brief. "
        "Fix the listed issues. Do not add invented statistics, citations or URLs. "
        "Do not leave placeholders."
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system),
            (
                "human",
                "Article request:\n{task}\n\nBrief JSON:\n{brief_json}\n\n"
                "Selected tools JSON:\n{tools_json}\n\n"
                "Issues found:\n{issues}\n\n"
                "Original article:\n{article}\n",
            ),
        ]
    )
    return prompt | llm | StrOutputParser()


def strip_code_fences(text: str) -> str:
    text = text.strip()
    match = re.search(
        r"```(?:json|markdown|md)?\s*\n(.*?)```",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if match:
        return match.group(1).strip()
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def extract_article(text: str) -> str:
    if not text or not text.strip():
        return ""
    article = strip_code_fences(text).strip()
    return f"{article}\n" if article else ""


def parse_json_obj(text: str) -> Dict[str, Any]:
    cleaned = strip_code_fences(text)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", cleaned)
        if not match:
            raise
        data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise ValueError("Ожидался JSON-объект")
    return data


def _as_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]
    return [str(value)]


def _task_language(task: str) -> str:
    letters = re.findall(r"[A-Za-zА-Яа-яЁё]", task)
    cyr = re.findall(r"[А-Яа-яЁё]", task)
    if letters and len(cyr) / len(letters) >= 0.4:
        return "ru"
    return "en"


def normalize_brief(data: Dict[str, Any], task: str) -> Dict[str, Any]:
    headings: List[str] = []
    raw_sections = data.get("sections") or []
    if isinstance(raw_sections, str):
        raw_sections = [raw_sections]
    for item in raw_sections:
        if isinstance(item, dict):
            heading = str(item.get("heading") or item.get("title") or "").strip()
        else:
            heading = str(item).strip()
        heading = re.sub(r"^#+\s*", "", heading).strip()
        if heading and heading not in headings:
            headings.append(heading)
    if len(headings) < 3:
        headings = ["Введение", "Основная часть", "Заключение"]

    try:
        target_words = int(data.get("target_words") or 900)
    except (TypeError, ValueError):
        target_words = 900
    target_words = max(600, min(target_words, 1200))

    language = str(data.get("language") or "").strip().lower()
    if language not in {"ru", "en"}:
        language = _task_language(task)

    title = str(data.get("title") or "").strip() or "Статья"
    return {
        "title": title,
        "language": language,
        "audience": str(data.get("audience") or "широкий читатель"),
        "goal": str(data.get("goal") or ""),
        "thesis": str(data.get("thesis") or ""),
        "tone": str(data.get("tone") or "ясный и конкретный"),
        "target_words": target_words,
        "sections": headings,
    }


def normalize_tools(data: Dict[str, Any]) -> Dict[str, Any]:
    constraints = _as_list(data.get("constraints"))
    required = "Не выдумывать числа, даты, ссылки и источники"
    if not any("выдум" in item.lower() or "invent" in item.lower() for item in constraints):
        constraints.insert(0, required)
    devices = _as_list(data.get("devices")) or [
        "крючок в первом абзаце",
        "пример в каждом смысловом разделе",
        "короткий вывод в конце",
    ]
    evidence = _as_list(data.get("evidence")) or [
        "определения",
        "сравнения",
        "пошаговые объяснения",
    ]
    return {
        "format": "markdown",
        "devices": devices,
        "evidence": evidence,
        "constraints": constraints,
        "notes": str(data.get("notes") or ""),
    }


def word_count(text: str) -> int:
    return len(re.findall(r"\w+", text, flags=re.UNICODE))


def minimal_article_review(article: str, brief: Dict[str, Any]) -> List[str]:
    """План, объём, язык и отсутствие заглушек."""
    issues: List[str] = []
    if not article or not article.strip():
        return ["Пустой текст"]

    titles = re.findall(r"^#\s+(.+?)\s*$", article, flags=re.MULTILINE)
    if not titles:
        issues.append("Нет заголовка первого уровня")
    elif brief["title"].casefold() not in titles[0].casefold():
        issues.append("Заголовок статьи не совпадает с планом")

    heading_lines = {
        re.sub(r"^#+\s*", "", line).strip().casefold()
        for line in article.splitlines()
        if line.strip()
    }
    for section in brief["sections"]:
        if section.casefold() not in heading_lines:
            issues.append(f"Нет раздела: {section}")

    count = word_count(article)
    minimum = int(brief["target_words"] * 0.6)
    if count < minimum:
        issues.append(
            f"Слишком коротко: {count} слов при плане около {brief['target_words']}"
        )

    if re.search(r"\b(TODO|TBD|lorem ipsum)\b", article, flags=re.IGNORECASE):
        issues.append("В тексте остались заглушки")
    if re.search(r"(вставьте|здесь будет|текст раздела)", article, flags=re.IGNORECASE):
        issues.append("В тексте остались заглушки")

    if brief["language"] == "ru":
        letters = re.findall(r"[A-Za-zА-Яа-яЁё]", article)
        cyr = re.findall(r"[А-Яа-яЁё]", article)
        if letters and len(cyr) / len(letters) < 0.6:
            issues.append("Статья должна быть на русском")
    return issues


def issue_rank(issues: List[str]) -> Tuple[int, int]:
    if any(item == "Пустой текст" for item in issues):
        return (2, len(issues))
    return (0, len(issues))


def slugify(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w]+", "_", text, flags=re.UNICODE)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "article"


def correct_article(
    review_chain,
    task: str,
    brief: Dict[str, Any],
    tools_json: str,
    article: str,
) -> str:
    current = article
    brief_json = json.dumps(brief, ensure_ascii=False)
    for attempt in (1, 2):
        issues = minimal_article_review(current, brief)
        if not issues:
            logger.info("review_chain: проверка пройдена")
            return current
        logger.info(
            "review_chain: попытка %d, замечания: %s",
            attempt,
            "; ".join(issues),
        )
        fixed = extract_article(
            review_chain.invoke(
                {
                    "task": task,
                    "brief_json": brief_json,
                    "tools_json": tools_json,
                    "issues": "\n".join(f"- {item}" for item in issues),
                    "article": current,
                }
            )
        )
        if not fixed.strip():
            logger.warning("review_chain: пустой ответ, оставляю предыдущий текст")
            break
        if issue_rank(minimal_article_review(fixed, brief)) < issue_rank(issues):
            current = fixed
        else:
            logger.info("review_chain: правка не улучшила текст, оставляю предыдущую версию")
            break
    final_issues = minimal_article_review(current, brief)
    if final_issues:
        print("[WARN] Проверка статьи нашла замечания:", file=sys.stderr)
        for item in final_issues:
            print(f"- {item}", file=sys.stderr)
    return current


def run_chain(task: str, out_dir: Path) -> Path:
    llm = get_llm()
    analysis_chain = build_analysis_chain(llm)
    tools_chain = build_tools_chain(llm)
    write_chain = build_write_chain(llm)
    review_chain = build_review_chain(llm)

    def analysis_step(task_text: str) -> Dict[str, Any]:
        # 1. Анализ темы: аудитория, тезис, объём и план разделов.
        logger.info("analysis_chain: старт")
        raw = analysis_chain.invoke({"task": task_text})
        try:
            brief = parse_json_obj(raw)
        except (json.JSONDecodeError, ValueError):
            logger.info("analysis_chain: повторный запрос строгого JSON")
            enforce = ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        "Return ONLY compact JSON. Keys: title, language, audience, "
                        "goal, thesis, tone, target_words, sections. No prose.",
                    ),
                    ("human", "Article request:\n{task}"),
                ]
            )
            raw = (enforce | llm | StrOutputParser()).invoke({"task": task_text})
            brief = parse_json_obj(raw)
        brief = normalize_brief(brief, task_text)
        brief_json = json.dumps(brief, ensure_ascii=False)
        logger.info(
            "analysis_chain: title=%s sections=%s words=%s",
            brief["title"],
            brief["sections"],
            brief["target_words"],
        )
        return {"task": task_text, "brief": brief, "brief_json": brief_json}

    def tools_step(state: Dict[str, Any]) -> Dict[str, Any]:
        # 2. Подбор приёмов, типов аргументов и ограничений.
        logger.info("tools_chain: старт")
        raw = tools_chain.invoke(
            {"task": state["task"], "brief_json": state["brief_json"]}
        )
        try:
            tools = parse_json_obj(raw)
        except (json.JSONDecodeError, ValueError):
            logger.info("tools_chain: повторный запрос строгого JSON")
            enforce = ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        "Return ONLY compact JSON. "
                        "Keys: format, devices, evidence, constraints, notes. No prose.",
                    ),
                    (
                        "human",
                        "Article request:\n{task}\n\nBrief JSON:\n{brief_json}",
                    ),
                ]
            )
            raw = (enforce | llm | StrOutputParser()).invoke(
                {"task": state["task"], "brief_json": state["brief_json"]}
            )
            tools = parse_json_obj(raw)
        tools = normalize_tools(tools)
        state["tools_json"] = json.dumps(tools, ensure_ascii=False)
        logger.info(
            "tools_chain: devices=%s evidence=%s",
            tools["devices"],
            tools["evidence"],
        )
        return state

    def write_step(state: Dict[str, Any]) -> Dict[str, Any]:
        # 3. Генерация полного текста.
        logger.info("write_chain: старт")
        raw = write_chain.invoke(
            {
                "task": state["task"],
                "brief_json": state["brief_json"],
                "tools_json": state["tools_json"],
            }
        )
        state["article"] = extract_article(raw)
        if not state["article"].strip():
            raise RuntimeError("write_chain вернул пустой текст")
        logger.info("write_chain: получено %d слов", word_count(state["article"]))
        return state

    def review_step(state: Dict[str, Any]) -> Dict[str, Any]:
        # 4. Проверка плана, объёма и заглушек; правка, если есть замечания.
        logger.info("review_chain: старт")
        state["article"] = correct_article(
            review_chain,
            state["task"],
            state["brief"],
            state["tools_json"],
            state["article"],
        )
        return state

    pipeline = (
        RunnableLambda(analysis_step)
        | RunnableLambda(tools_step)
        | RunnableLambda(write_step)
        | RunnableLambda(review_step)
    )
    state = pipeline.invoke(task)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"article_{slugify(task)[:60]}.md"
    out_path.write_text(state["article"], encoding="utf-8")
    logger.info("Файл записан: %s", out_path.resolve())
    return out_path


def main(argv: List[str] | None = None) -> int:
    setup_logger()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="Написать статью: анализ, приёмы, текст, ревью."
    )
    parser.add_argument("task", type=str, help="Тема или задание для статьи")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=".",
        help="Куда сохранить .md файл (по умолчанию текущая папка)",
    )
    args = parser.parse_args(argv)
    task = args.task.strip()
    if not task:
        parser.error("Пустая тема статьи")

    try:
        out_file = run_chain(task, Path(args.out_dir))
    except Exception as exc:
        logger.error("Ошибка цепочки: %s", exc)
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(str(out_file.resolve()))
    return 0


if __name__ == "__main__":
    # python article.py "Как устроены цепочки запросов в LangChain"
    sys.exit(main())
