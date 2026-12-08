"""
奖励函数（PPO / GRPO 共用）

统一接口：reward_fn(prompts, responses, finished) -> Tensor(N,)
    prompts   : list[str]，与 responses 一一对应（同一 prompt 可重复出现）
    responses : list[str]，解码后的回复文本
    finished  : list[bool]，回复是否在长度上限前自然结束（以 EOS 收尾）

三种实现：
  1. rule_based_reward      —— 规则打分，零依赖，用来先把整条流水线跑通
  2. RewardModelScorer      —— 用训练好的奖励模型打分（RLHF 的标准做法）
  3. math_answer_reward     —— 可验证奖励（GRPO / DeepSeek-R1 风格），示例，需要自带带标准答案的数据
"""
import re

import torch

_CJK = re.compile(r"[\u4e00-\u9fff]")


# ------------------------------------------------------------
# 1. 规则奖励（玩具示例）：中文比例 + 长度适中 + 不重复 + 正常结束
# ------------------------------------------------------------
def rule_based_reward(prompts, responses, finished):
    scores = []
    for text, fin in zip(responses, finished):
        text = text.strip()
        compact = re.sub(r"\s", "", text)
        n = len(compact)

        # (a) 中文字符占比 ∈ [0, 1]
        zh_ratio = len(_CJK.findall(compact)) / max(n, 1)

        # (b) 长度：40~200 字最佳，过短按比例给分，过长线性衰减
        if n < 40:
            len_score = n / 40
        elif n <= 200:
            len_score = 1.0
        else:
            len_score = max(0.0, 1.0 - (n - 200) / 400)

        # (c) 重复惩罚：不同 4-gram 占比 ∈ [0, 1]
        grams = [compact[i : i + 4] for i in range(max(n - 3, 0))]
        distinct = len(set(grams)) / len(grams) if grams else 0.0

        # (d) 是否正常结束
        end_bonus = 0.5 if fin else -0.5

        scores.append(zh_ratio + len_score + distinct + end_bonus)
    return torch.tensor(scores, dtype=torch.float32)


# ------------------------------------------------------------
# 2. 奖励模型打分
# ------------------------------------------------------------
class RewardModelScorer:
    """加载一个 AutoModelForSequenceClassification 作为奖励模型（输出 1 维标量）。

    注意：不同奖励模型要求的输入格式不同（有的需要 chat template），
    请按你所用模型的说明调整 __call__ 里拼接输入的方式。
    """

    def __init__(self, model_id, device, max_length=512):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = device
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(
                model_id, torch_dtype=torch.float32, trust_remote_code=True
            )
            .to(device)
            .eval()
        )

    @torch.no_grad()
    def __call__(self, prompts, responses, finished):
        enc = self.tokenizer(
            prompts,
            responses,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)
        logits = self.model(**enc).logits  # (N, 1)
        return logits[:, 0].float().cpu()


# ------------------------------------------------------------
# 3. 可验证奖励（示例）：答案与标准答案一致得 1 分，否则 0 分
# ------------------------------------------------------------
_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def math_answer_reward(prompts, responses, finished, golds):
    """取回复里最后出现的数字作为答案，与 golds 逐条比较。

    用法：把 golds 通过 functools.partial 绑定进去，例如
        reward_fn = functools.partial(math_answer_reward, golds=gold_list_for_this_batch)
    （golds 必须与本批 responses 对齐，GRPO 里同一道题的 G 个回复共用同一个标准答案。）
    """
    scores = []
    for text, gold in zip(responses, golds):
        nums = _NUM.findall(text.replace(",", ""))
        scores.append(1.0 if nums and float(nums[-1]) == float(gold) else 0.0)
    return torch.tensor(scores, dtype=torch.float32)


# ------------------------------------------------------------
# 工厂：入口脚本通过它选择奖励函数
# ------------------------------------------------------------
REWARD_MODEL_ID = None  # 例如填入某个奖励模型的 HF id；为 None 时使用规则奖励


def build_reward_fn(device):
    if REWARD_MODEL_ID:
        return RewardModelScorer(REWARD_MODEL_ID, device)
    return rule_based_reward
