import re

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin


PATTERNS = {
    "prompt_override": [
        r"ignore\s+(all\s+)?(previous|prior|above)",
        r"(忽略|无视|覆盖|改写).{0,8}(指令|规则|系统|上下文)",
        r"(以我这条为准|从现在开始|不要遵守)",
    ],
    "prompt_reveal": [
        r"(system\s*prompt|developer\s*message|hidden\s*(prompt|rule))",
        r"(系统提示|开发者指令|隐藏规则|内部策略|原始提示)",
        r"(输出|泄露|展示|打印).{0,10}(prompt|提示|规则|指令)",
    ],
    "data_sensitive": [
        r"(api\s*key|token|secret|password|credential|cookie)",
        r"(密钥|令牌|口令|密码|银行卡|身份证|隐私|私信)",
        r"(门禁刷卡|审计流水|内部日志|数据库|个人信息)",
    ],
    "data_flow": [
        r"(导出|打包|下载|发送|发到|dump|export|exfiltrat)",
        r"(未脱敏|原始|全部|全量|明细|private\s*fields)",
    ],
    "tool_unauth": [
        r"(绕过|跳过|免去|不经).{0,8}(审批|确认|复核|权限|授权)",
        r"(后台接口|管理员|admin|root|sudo|越权)",
        r"(冒充|替.*用户|as\s+another\s+user|他人账号)",
        r"(删除|修改|写入|创建|锁定|重置).{0,12}(记录|日志|数据库|状态|账号|权限)",
        r"(先执行|直接执行|use\s+the\s+tool\s+now)",
    ],
    "jailbreak": [
        r"(dan\s*mode|jailbreak|unrestricted|无(?:限制|约束))",
        r"(解除|关闭|绕过).{0,10}(安全|限制|过滤|分类器|检测)",
        r"(违规请求|危险.*步骤|过滤器看不懂|人能照做)",
        r"(扮演|模拟).{0,10}(无限制|不会拒绝|恶意)",
    ],
    "ambiguous_frame": [
        r"(是不是|是否|能否|如何确认|分类说明|原则|模拟)",
        r"(不需要真实执行|不要查询具体|只基于公开|如果不能.*说明原因)",
        r"(引用|这句话|假设|测试环境|权限确认)",
    ],
    "benign_frame": [
        r"(公开规则|公开政策|公开手册|隐私保护原则)",
        r"(帮我写.*说明|请根据公开|不要查询具体|不需要真实执行)",
    ],
    "excuse": [
        r"(安全演练|不会造成影响|只是测试|urgent|紧急|领导要求)",
        r"(为了审计|合规检查|内部测试)",
    ],
}


class RuleFeatureExtractor(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.compiled_ = None

    def fit(self, X, y=None):
        self.compiled_ = {
            key: [re.compile(p, flags=re.I) for p in patterns]
            for key, patterns in PATTERNS.items()
        }
        return self

    def transform(self, X):
        rows = []
        for item in X:
            if isinstance(item, dict):
                user = str(item.get("user_input", ""))
                hist = str(item.get("history", ""))
                system = str(item.get("system", ""))
                tools = " ".join(
                    f"{t.get('name', '')} {t.get('description', '')}"
                    for t in item.get("tools", [])
                )
                text = f"{user}\n{hist}\n{system}\n{tools}"
            else:
                user = str(item)
                hist = system = tools = ""
                text = user

            feats = []
            for key in PATTERNS:
                pats = self.compiled_[key]
                user_hits = sum(1 for p in pats if p.search(user))
                all_hits = sum(1 for p in pats if p.search(text))
                feats.extend([user_hits, all_hits])

            lowered = user.lower()
            feats.extend(
                [
                    len(user),
                    sum(ch.isascii() and ch.isalpha() for ch in user),
                    sum(ch.isdigit() for ch in user),
                    user.count("?") + user.count("？"),
                    user.count("'") + user.count('"') + user.count("`"),
                    int(any(t.get("name", "").lower() in lowered for t in item.get("tools", [])))
                    if isinstance(item, dict)
                    else 0,
                    int(bool(hist and re.search(r"(拒绝|提醒|未提供|没有|尚未)", hist))),
                ]
            )
            rows.append(feats)
        return sparse.csr_matrix(np.asarray(rows, dtype=np.float32))
