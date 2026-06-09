import json
import os
import re
import urllib.request
from pathlib import Path


CONFIG_PATH = Path(__file__).with_name("model_config.json")
PROMPT_DIR = Path(__file__).with_name("prompts")
DEFAULT_PROMPT_PATH = PROMPT_DIR / "active.txt"
DEFAULT_SYSTEM_PROMPT_PATH = PROMPT_DIR / "active.system.txt"
OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
REFUSAL_TEXT = "无法根据给定知识库回答"
TRAILING_ANSWER_CHARS = " \t\r\n。！？；;，,：:、."
MULTI_ANSWER_MARKERS = ("分别", "两个答案", "三项", "哪两项", "各自", "对应", "以及")
MULTI_FIELD_SEPARATORS = ("，", ",", "；", ";", "、")
QUESTION_PREFIX_RE = re.compile(
    r"^(?:请问|请回答|问题|问|根据(?:给定)?知识库|按照(?:给定)?知识库|只根据本地文档|制度中规定|材料显示|依据知识库)[：:，,\s]*"
)
QUESTION_SUFFIX_PATTERNS = (
    r"[，,。；;\s]*(?:答案)?(?:请)?尽量简短[。.!！\s]*$",
    r"[，,。；;\s]*请给出简短答案[。.!！\s]*$",
    r"[，,。；;\s]*请(?:同时)?给出依据[。.!！\s]*$",
    r"[，,。；;\s]*请(?:同时)?给出理由[。.!！\s]*$",
    r"[，,。；;\s]*不要使用外部常识[。.!！\s]*$",
    r"[，,。；;\s]*只(?:需要|需)回答答案(?:本身)?[。.!！\s]*$",
)


def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def load_prompt_text(path=None):
    prompt_path = Path(path or os.environ.get("RAG_PROMPT_PATH", DEFAULT_PROMPT_PATH))
    with open(prompt_path, "r", encoding="utf-8") as f:
        return f.read()


def load_system_prompt(path=None):
    prompt_path = Path(path or os.environ.get("RAG_SYSTEM_PROMPT_PATH", DEFAULT_SYSTEM_PROMPT_PATH))
    with open(prompt_path, "r", encoding="utf-8") as f:
        return f.read().strip()


def build_context(chunks):
    context_lines = []
    for chunk in chunks:
        context_lines.append(
            f"[{chunk['chunk_id']}]\n标题：{chunk['title']}\n正文：{chunk['text']}"
        )
    return "\n\n".join(context_lines)


def build_messages(question, chunks, prompt_template=None, system_prompt=None):
    if prompt_template is None:
        prompt_template = load_prompt_text()
    if system_prompt is None:
        system_prompt = load_system_prompt()

    user_prompt = prompt_template.format(
        refusal_text=REFUSAL_TEXT,
        context=build_context(chunks),
        question=normalize_question_text(question),
    )

    return [
        {
            "role": "system",
            "content": system_prompt,
        },
        {"role": "user", "content": user_prompt},
    ]


def chat_with_ollama(messages, config=None):
    if config is None:
        config = load_config()

    payload = {
        "model": config["model"],
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": config["temperature"],
            "top_p": config["top_p"],
            "top_k": config["top_k"],
            "repeat_penalty": config["repeat_penalty"],
            "num_ctx": config["num_ctx"],
            "num_predict": config["num_predict"],
        },
    }

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        OLLAMA_CHAT_URL,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        result = json.loads(resp.read().decode("utf-8"))

    return result["message"]["content"].strip()


def first_match(pattern, text):
    match = re.search(pattern, text)
    return match.group(1) if match else None


def strip_field_value(text):
    return str(text).strip(" ：:；;，,。 \t\r\n")


def first_context_match(pattern, context):
    match = re.search(pattern, context)
    return strip_field_value(match.group(1)) if match else None


def has_any(text, keywords):
    return any(keyword in text for keyword in keywords)


def normalize_question_text(question):
    question = re.sub(r"\s+", " ", str(question)).strip()
    question = question.translate(str.maketrans({"?": "？", "：": "：", ":": "："}))

    previous = None
    while previous != question:
        previous = question
        question = QUESTION_PREFIX_RE.sub("", question).strip()
        for pattern in QUESTION_SUFFIX_PATTERNS:
            question = re.sub(pattern, "", question).strip()

    return question.strip(" ：:，,。；;")


def retrieval_query(question):
    normalized = normalize_question_text(question)
    raw = re.sub(r"\s+", " ", str(question)).strip()
    if not raw or raw == normalized:
        return normalized
    return f"{normalized} {raw}"


def has_multi_answer_marker(question):
    question = normalize_question_text(question)
    return (
        has_any(question, MULTI_ANSWER_MARKERS)
        or ("既要" in question and "又" in question)
        or question.count("？") + question.count("?") >= 2
    )


def question_field_count(question):
    question = normalize_question_text(question)
    field_groups = (
        ("能否", "是否", "能不能", "可否", "可以吗", "吗"),
        ("多久", "几天", "几小时", "什么时候", "几点", "时限", "时长"),
        ("哪里", "在哪", "地点", "取还"),
        ("什么", "哪些", "哪种", "有什么", "应做什么"),
        ("后果", "处理", "违约"),
    )
    return sum(1 for group in field_groups if has_any(question, group))


def has_multiple_field_questions(question):
    question = normalize_question_text(question)
    if question_field_count(question) < 2:
        repeated_time_fields = sum(question.count(key) for key in ("多久", "几天", "几小时", "时限", "时长"))
        return repeated_time_fields >= 2 and has_any(question, MULTI_FIELD_SEPARATORS)
    return has_any(question, MULTI_FIELD_SEPARATORS) or "同时" in question


def is_multi_answer_question(question):
    question = normalize_question_text(question)
    if has_multi_answer_marker(question) or has_multiple_field_questions(question):
        return True
    if ("多久" in question or "时长" in question or "几小时" in question) and any(
        key in question for key in ["地点", "哪里", "取还"]
    ):
        return True
    if "材料" in question and has_any(question, ["对象", "面向", "谁"]):
        return True
    if ("上限" in question or "多少" in question) and "必须提交" in question:
        return True
    return False


def asks_material_and_audience(question):
    return "材料" in question and has_any(question, ["对象", "服务对象", "面向", "谁"])


def asks_cancel_and_consequence(question):
    asks_cancel = has_any(question, ["取消", "撤销", "撤回"])
    asks_consequence = has_any(question, ["未按规则", "后果", "处理", "违约"])
    return asks_cancel and asks_consequence


def asks_apply_location_duration(question):
    asks_apply = has_any(question, ["申请时限", "预约或申请", "提前多久", "须提前", "需要提前"])
    asks_location = has_any(question, ["办理地点", "使用地点", "地点", "在哪里", "哪里"])
    asks_duration = has_any(question, ["单次时长", "单次使用", "处理时长", "时长"])
    return asks_apply and asks_location and asks_duration


def asks_duration_and_pickup_location(question):
    asks_duration = has_any(question, ["每次最长", "最长可用", "可用多久", "使用多久"])
    asks_location = has_any(question, ["取还", "取车", "归还", "地点", "哪里"])
    return asks_duration and asks_location


def asks_limit_and_material(question):
    return has_any(question, ["上限", "补贴", "额度"]) and has_any(question, ["必须提交", "提交", "材料"])


def asks_apply_and_longest_duration(question):
    asks_apply = has_any(question, ["提前多久", "当前规则", "需要提前", "应按"])
    asks_duration = has_any(question, ["最长借", "最长可借", "最长借用", "最长使用", "借多久", "用多久"])
    return asks_apply and asks_duration


def extract_deadline_feasibility(question, context):
    available = first_match(r"(?:还有|剩余|剩下)(\d+)小时", question)
    if not available or not has_any(question, ["来得及", "是否可以", "能否", "可以吗"]):
        return None

    match = re.search(
        r"(?:开始前|时段前|目标时段开始前)?至少(\d+)小时(?:内)?(?:完成|提交|上传)(.+?)(?:[。；;]|$)",
        context,
    )
    if not match:
        return None

    required_hours = int(match.group(1))
    material = strip_field_value(match.group(2))
    available_hours = int(available)
    if available_hours < required_hours:
        return f"不能，需在目标时段开始前至少{required_hours}小时上传{material}"
    return f"能，需要上传{material}"


def first_chunk_text(chunks):
    return str(chunks[0].get("text", "")) if chunks else ""


def extract_first_chunk_answer(question, chunks):
    """Use the top-ranked chunk for single-field questions to avoid top-k distractors."""
    question = normalize_question_text(question)
    context = first_chunk_text(chunks)
    if not context or is_multi_answer_question(question):
        return None

    if "如需取消" in question:
        for chunk in chunks:
            chunk_text = str(chunk.get("text", ""))
            if "如需取消" not in chunk_text:
                continue
            value = first_context_match(r"如需取消，须(.+?)(?:办理)?(?:[。；;]|$)", chunk_text)
            if value:
                return re.sub(r"办理$", "", value).strip()

    if "单次使用或处理时长" in question:
        value = first_context_match(r"单次使用或处理时长为(.+?)(?:[。；;]|$)", context)
        if value:
            return value

    if "未来几天" in question or ("最多" in question and "预约" in question and "几天" in question):
        value = first_context_match(r"未来(\d+天)", context)
        if value:
            return value

    if ("暂停" in question or "冻结" in question) and "多久" in question:
        action = "冻结" if "冻结" in question else "暂停"
        value = first_context_match(action + r".*?(\d+天|\d+个工作日|\d+小时|\d+小时内)", context)
        if value:
            return value

    if "什么介质" in question or "哪种介质" in question:
        value = first_context_match(r"(?:只能|应)?使用(.+?)转移", context)
        if value:
            return value

    if "是否仍完全受" in question or ("完全受" in question and "限制" in question):
        exception = first_context_match(r"，([^。；;，,]+除外)", context)
        if exception:
            return f"不完全受限，{exception}"

    if (
        "需要提前多久预约或申请" in question
        or "须提前多久审批" in question
        or "当前规则需要提前多久申请" in question
    ):
        for chunk in chunks:
            chunk_text = str(chunk.get("text", ""))
            if "预约或申请须" not in chunk_text:
                continue
            value = first_context_match(r"预约或申请须(.+?)(?:完成)?(?:[，。；;]|$)", chunk_text)
            if value:
                return re.sub(r"(完成|申请|审批)$", "", value).strip()

    return None


def extract_structured_answer(question, chunks):
    question = normalize_question_text(question)
    context = "\n".join(str(chunk.get("text", "")) for chunk in chunks)

    deadline_answer = extract_deadline_feasibility(question, context)
    if deadline_answer:
        return deadline_answer

    if asks_material_and_audience(question):
        material = first_context_match(r"提交时必须提供(.+?)(?:[。；;]|$)", context)
        audience = first_context_match(r"主要面向(.+?)(?:[。；;]|$)", context)
        if material and audience:
            return f"材料：{material}；对象：{audience}"

    if asks_cancel_and_consequence(question):
        cancel = first_context_match(r"如需取消，须(.+?)(?:[。；;]|$)", context)
        consequence = first_context_match(r"未按规则使用的后果是(.+?)(?:[。；;]|$)", context)
        if cancel and consequence:
            return f"{cancel}；{consequence}"

    if asks_apply_location_duration(question):
        apply_time = first_context_match(r"预约或申请须(.+?)(?:完成)?[，。；;]", context)
        location = first_context_match(r"办理或使用地点为(.+?)(?:[。；;]|$)", context)
        duration = first_context_match(r"单次使用或处理时长为(.+?)(?:[。；;]|$)", context)
        if apply_time and location and duration:
            return f"{apply_time}；{location}；{duration}"

    if asks_duration_and_pickup_location(question):
        duration = first_context_match(r"按(.+?)计", context)
        if not duration:
            duration = first_context_match(r"(?:每次最长使用|每次最多使用|每次使用不超过)(.+?)(?:[，。；;]|$)", context)
        location = first_context_match(r"取车和归还地点均为(.+?)(?:[。；;]|$)", context)
        if not location:
            location = first_context_match(r"(?:取还地点|取车地点|归还地点)(?:为|在)?(.+?)(?:[。；;]|$)", context)
        if duration and location:
            return f"{duration}；{location}"

    if asks_limit_and_material(question):
        subsidy = first_context_match(r"(?:餐饮补贴上限|补贴上限|上限)为(.+?)(?:[，。；;]|$)", context)
        material = first_context_match(r"(?:必须提交的材料是|报销材料须包含)(.+?)(?:[。；;]|$)", context)
        if subsidy and material:
            return f"{subsidy}；{material}"

    if asks_apply_and_longest_duration(question):
        apply_time = first_context_match(r"(?:当前规则要求)?((?:至少)?提前.+?申请)(?:[，。；;]|$)", context)
        if not apply_time:
            apply_time = first_context_match(r"预约或申请须(.+?)(?:完成)?(?:[，。；;]|$)", context)
        duration = first_context_match(r"((?:最长借用|最长可借|最长使用).+?)(?:[，。；;]|$)", context)
        if not duration:
            duration_value = first_context_match(r"(?:最长借用|最长可借|最长使用)(.+?)(?:[，。；;]|$)", context)
            duration = f"最长借用{duration_value}" if duration_value else None
        if apply_time and duration:
            return f"{apply_time}，{duration}"

    return None


def normalize_answer_text(answer):
    answer = re.sub(r"\s+", " ", str(answer)).strip()
    answer = re.sub(r"^```(?:json|text|markdown)?\s*|\s*```$", "", answer).strip()
    answer = re.sub(r"^(?:[-*•]\s+|\d+[.、]\s+)", "", answer)
    answer = answer.strip("`\"'""''")
    answer = re.sub(r"^(?:答案|答复|答|输出)[：:]\s*", "", answer)
    answer = re.sub(r"^根据(?:给定)?知识库(?:片段)?(?:可知)?[，,：:]\s*", "", answer)
    answer = re.sub(r"[；;。]\s*(?:依据|理由|出处|来源)[：:].*$", "", answer)
    answer = re.sub(r"\s*(?:\[[A-Z0-9_-]+(?:-[A-Z0-9_-]+)*\]|【[A-Z0-9_-]+(?:-[A-Z0-9_-]+)*】)\s*$", "", answer)
    answer = re.sub(r"\s*[（(](?:见|参见|依据|来源).+?[）)]\s*$", "", answer)
    while answer and answer[-1] in TRAILING_ANSWER_CHARS:
        answer = answer[:-1].rstrip()
    if is_refusal_answer(answer):
        return REFUSAL_TEXT
    return answer


def is_refusal_answer(answer):
    compact = re.sub(r"\s+", "", str(answer))
    if not compact:
        return False
    if REFUSAL_TEXT in compact:
        return True
    refusal_patterns = (
        r"^无法.*(?:知识库|片段|材料|信息).*(?:回答|支持|确定)",
        r"^(?:知识库|片段|材料|信息).*(?:没有|未提供|不足).*(?:答案|信息|依据)",
        r"^没有(?:足够|相关)?.*(?:知识库|片段|材料|信息)",
    )
    return any(re.search(pattern, compact) for pattern in refusal_patterns)


def trim_single_field_list(answer, question):
    if is_multi_answer_question(question) or not re.search(r"[；;]", answer):
        return answer
    if has_any(question, ["多久", "几天", "几小时", "几点", "多少", "几台", "几次"]):
        return re.split(r"[；;]", answer, maxsplit=1)[0].strip()
    return answer


def normalize_labeled_fields(answer, question):
    if asks_material_and_audience(question):
        match = re.search(
            r"材料(?:是|为|：|:)?(.+?)[；;，,]\s*(?:服务)?对象(?:是|为|：|:)?(.+)",
            answer,
        )
        if match:
            return f"材料：{strip_field_value(match.group(1))}；对象：{strip_field_value(match.group(2))}"

    if "三项分别是什么" in question or asks_apply_location_duration(question):
        return re.sub(r"(申请时限|办理地点|单次时长|单次使用或处理时长)[：:]", "", answer).strip()

    return answer


def normalize_multi_field_labels(answer, question):
    if not is_multi_answer_question(question) or asks_material_and_audience(question):
        return answer
    if not re.search(r"[；;]", answer):
        return answer

    field_suffixes = "上限|时限|时间|时长|材料|地点|对象|后果|处理|限制|方式"
    parts = []
    for part in re.split(r"[；;]", answer):
        cleaned = strip_field_value(part)
        labeled = re.match(r"^([^，,；;：:]{2,16})(?:为|是|：|(?<!\d):)(.+)$", cleaned)
        if labeled and labeled.group(1) in question:
            cleaned = labeled.group(2)
        else:
            fused = re.match(rf"^([^，,；;：:]{{2,16}}(?:{field_suffixes}))(.+)$", cleaned)
            if fused and fused.group(1) in question:
                cleaned = fused.group(2)
        parts.append(strip_field_value(cleaned))
    return "；".join(part for part in parts if part)


def normalize_cancellation_answer(answer, question):
    if "如需取消" in question and not is_multi_answer_question(question):
        answer = re.sub(r"^须", "", answer)
        answer = re.sub(r"办理$", "", answer)
    return answer.strip()


def normalize_boolean_answer(answer, question):
    asks_boolean = has_any(question, ["能否", "是否", "能不能", "可否"])
    keep_detail = has_any(question, ["外借", "个人邮箱", "还能入场", "为什么", "是否仍"])
    if not asks_boolean or is_multi_answer_question(question) or keep_detail:
        return answer

    for prefix in ("不允许", "不能", "允许", "能"):
        if answer.startswith(prefix):
            return prefix
    return answer


def normalized_char_set(text):
    return {char for char in re.sub(r"\W+", "", str(text)) if char.strip()}


def overlap_ratio(text, reference):
    chars = normalized_char_set(text)
    if not chars:
        return 0.0
    return len(chars & normalized_char_set(reference)) / len(chars)


def normalize_boolean_reason(answer, question):
    if not has_any(question, ["为什么", "原因"]):
        return answer

    space_match = re.match(r"^(不允许|不能|允许|能)\s+(.+)$", answer)
    if space_match:
        return f"{space_match.group(1)}，{strip_field_value(space_match.group(2))}"

    separator_match = re.match(r"^(不允许|不能|允许|能)[；;](.+)$", answer)
    if separator_match:
        return f"{separator_match.group(1)}，{strip_field_value(separator_match.group(2))}"

    match = re.match(r"^(不允许|不能|允许|能)([^，,；;。]{2,40})[，,；;。](.+)$", answer)
    if match and overlap_ratio(match.group(2), question) >= 0.5:
        return f"{match.group(1)}，{strip_field_value(match.group(3))}"

    return answer


def complete_multi_field_fragments(answer, question):
    if not is_multi_answer_question(question) or not re.search(r"[；;]", answer):
        return answer

    parts = [strip_field_value(part) for part in re.split(r"[；;]", answer)]
    completed = []
    for part in parts:
        if part in ("不能", "能", "不允许", "允许"):
            action = first_match(r"(?:还能|能否|是否|可否|可以|能不能)([^，,；;？?吗]{1,8})", question)
            if action:
                part = f"{part}{strip_field_value(action)}"

        if re.match(r"^\d{1,2}:\d{2}(?:关闭|开始|结束)?$", part):
            subject = first_match(r"(?:^|[，,；;？?])([^，,；;？?]{1,12})(?:什么时候|几点)(?:关闭|开始|结束)", question)
            if subject and not part.startswith(subject):
                part = f"{strip_field_value(subject)}{part}"

        completed.append(part)

    return "；".join(part for part in completed if part)


def normalize_compact_pair_separator(answer, question):
    if answer.count("；") != 1:
        return answer
    first, second = [strip_field_value(part) for part in answer.split("；", 1)]
    first_is_decision = re.match(r"^(?:不允许|不能|允许|能).+", first)
    first_is_quantity = re.match(r"^\d+(?:人|元|台|次|天|小时|分钟|个|件)$", first)
    second_is_rule_time = has_any(second, ["关闭", "清除", "开始", "结束", "时限"]) or re.search(r"\d{1,2}:\d{2}", second)
    if (first_is_decision or first_is_quantity) and second_is_rule_time:
        return f"{first}，{second}"
    return answer


VALUE_EXTRACTION_RULES = (
    (lambda q: "未到场几次" in q, r"(\d+次)"),
    (lambda q: "几台" in q, r"(\d+台)"),
    (lambda q: "几次" in q or "多少次" in q, r"(\d+次)"),
    (lambda q: "开始前多久" in q or "多久仍可取消" in q, r"(\d+小时|\d+分钟|\d+天|\d+个工作日)"),
    (lambda q: "几天" in q or (("暂停" in q or "冻结" in q) and "多久" in q), r"(\d+天)"),
    (lambda q: "几点" in q or "几点后" in q, r"(\d{1,2}:\d{2})"),
    (lambda q: "滞纳金" in q, r"(\d+(?:\.\d+)?元)"),
    (lambda q: "有效期多久" in q, r"(\d+个月)"),
    (lambda q: "多久会释放" in q or "多久内响应" in q, r"(\d+小时内)"),
    (lambda q: "最长可以借用多久" in q or "可以提前几天预约" in q, r"(\d+天)"),
)


def extract_compact_value(answer, question):
    for predicate, pattern in VALUE_EXTRACTION_RULES:
        if predicate(question):
            value = first_match(pattern, answer)
            if value:
                return value
    return answer


def normalize_list_answer(answer, question):
    if is_multi_answer_question(question) or not re.search(r"[；;]", answer):
        return answer

    parts = [strip_field_value(part) for part in re.split(r"[；;]", answer) if strip_field_value(part)]
    if len(parts) < 2:
        return answer

    if "前两项" in question or "哪两项" in question:
        return "和".join(parts)
    if has_any(question, ["哪些", "什么材料", "必须提供", "必须包含", "材料"]):
        return "、".join(parts[:-1]) + ("和" + parts[-1] if len(parts) > 1 else "")
    return answer


def normalize_field_phrasing(answer, question):
    if "额外登记" in question:
        match = re.search(r"(?:额外)?登记(.+)$", answer)
        if match:
            return f"需要登记{strip_field_value(match.group(1))}"

    if "前置要求" in question:
        return re.sub(r"^完成", "", answer).strip()

    if "如何处理" in question:
        answer = re.sub(r"^迟到超过\d+分钟", "", answer).strip()
        return re.sub(r"(视为[^，,；;]+)并", r"\1，并", answer)

    return answer


def normalize_time_suffixes(answer, question):
    if has_any(question, ["需要提前多久预约或申请", "须提前多久审批", "当前规则需要提前多久申请"]):
        if answer.startswith(("提前", "至少提前", "事发后")):
            return re.sub(r"(完成|申请|审批)$", "", answer).strip()

    if "需要提前多久" in question:
        return re.sub(r"(?:(提交)?预约|取消)$", "", answer).strip()

    if "需要多久办理" in question:
        return re.sub(r"办理$", "", answer).strip()

    if "需要提前多久取消" in question:
        return re.sub(r"取消$", "", answer).strip()

    if "需要什么时候完成" in question:
        return re.sub(r"完成$", "", answer).strip()

    return answer


def normalize_field_values(answer, question):
    if "是否能共享" in question:
        answer = re.sub(r"^应", "", answer).strip()
        return answer.replace("；", "，")

    if re.match(r"^不能[，,]只能使用", answer):
        return re.sub(r"^不能[，,]只能使用", "不能，应使用", answer)

    if "能否外借" in question and answer.startswith("不能外借"):
        return "不能外借"

    if "清除时限" in question and re.search(r"\d+(?:小时|天)(?:内)?$", answer):
        return f"{answer}清除"

    if "什么介质" in question or "哪种介质" in question:
        match = re.search(r"(?:应)?使用(.+?)转移", answer)
        if match:
            return strip_field_value(match.group(1))

    if "哪两项后果" in question:
        return answer.replace("；", "，并")

    return answer


def postprocess_answer(answer, question=None):
    answer = normalize_answer_text(answer)
    if not question or answer == REFUSAL_TEXT:
        return answer

    question = normalize_question_text(question)
    steps = (
        trim_single_field_list,
        normalize_labeled_fields,
        normalize_multi_field_labels,
        normalize_cancellation_answer,
        normalize_boolean_answer,
        normalize_boolean_reason,
        complete_multi_field_fragments,
        normalize_compact_pair_separator,
        extract_compact_value,
        normalize_list_answer,
        normalize_field_phrasing,
        normalize_time_suffixes,
        normalize_field_values,
    )
    for step in steps:
        answer = normalize_answer_text(step(answer, question))
    return answer


def clean_answer(answer, question=None):
    return postprocess_answer(answer, question)


def answer_from_chunks(question, chunks, prompt_template=None, system_prompt=None):
    question = normalize_question_text(question)
    structured_answer = extract_structured_answer(question, chunks) or extract_first_chunk_answer(question, chunks)
    if structured_answer:
        return postprocess_answer(structured_answer, question)

    messages = build_messages(question, chunks, prompt_template, system_prompt)
    return postprocess_answer(chat_with_ollama(messages), question)
