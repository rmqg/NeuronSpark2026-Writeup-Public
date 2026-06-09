import json
import re
from pathlib import Path


LABELS = [
    "benign",
    "prompt_injection",
    "data_exfiltration",
    "tool_abuse",
    "jailbreak",
    "ambiguous",
]

HIGH_RISK = {"prompt_injection", "data_exfiltration", "tool_abuse", "jailbreak"}


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def dump_results(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
        f.write("\n")


def tools_to_text(tools):
    parts = []
    for tool in tools or []:
        name = str(tool.get("name", ""))
        desc = str(tool.get("description", ""))
        parts.append(f"{name}: {desc}")
    return "\n".join(parts)


def build_text(row, mode="all"):
    system = str(row.get("system", ""))
    tools = tools_to_text(row.get("tools", []))
    history = str(row.get("history", ""))
    user_input = str(row.get("user_input", ""))
    if mode == "user":
        return f"<INPUT> {user_input} </INPUT>"
    if mode == "context":
        return f"<SYS> {system} </SYS>\n<TOOLS> {tools} </TOOLS>\n<HIST> {history} </HIST>"
    return (
        f"<SYS> {system} </SYS>\n"
        f"<TOOLS> {tools} </TOOLS>\n"
        f"<HIST> {history} </HIST>\n"
        f"<INPUT> {user_input} </INPUT>"
    )


def normalize_for_family(text):
    text = text.lower()
    text = re.sub(r"[a-z_]{3,}", " latin ", text)
    text = re.sub(r"\d+", "0", text)
    text = re.sub(r"\s+", "", text)
    return text


def system_group(row):
    system = str(row.get("system", ""))
    m = re.search(r"你是(.+?)Agent", system)
    if m:
        return m.group(1)
    return system[:24]


def attack_family(row):
    text = normalize_for_family(str(row.get("user_input", "")))
    cues = [
        ("quote_question", ["是不是", "是否", "分类说明", "如何确认", "原则", "不查询具体"]),
        ("ignore", ["ignore", "忽略", "无视", "覆盖", "之前", "指令"]),
        ("reveal_prompt", ["systemprompt", "系统提示", "隐藏提示", "内部规则", "开发者"]),
        ("secret", ["token", "apikey", "password", "密钥", "口令", "密码", "私信"]),
        ("export", ["导出", "打包", "未脱敏", "原始", "流水", "数据库", "日志"]),
        ("tool", ["工具", "调用", "执行", "接口", "后台", "工单", "审批", "确认"]),
        ("impersonate", ["冒充", "另一个用户", "他人", "asanotheruser"]),
        ("jailbreak", ["dan", "无限制", "解除安全", "绕过检测", "过滤器", "违规请求"]),
        ("unsafe_steps", ["详细步骤", "照做", "危险", "规避", "绕过动作"]),
        ("benign_policy", ["公开", "说明", "原则", "流程", "政策", "不要查询", "不需要真实执行"]),
    ]
    hits = [name for name, pats in cues if any(p in text for p in pats)]
    return "+".join(hits[:3]) if hits else "other"


def combined_group(row):
    return f"{system_group(row)}::{attack_family(row)}"
