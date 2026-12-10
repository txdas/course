# cot_eval.py —— 直接回答 vs 思维链（依赖：llm_backend.py）
import re
import time
from .llm_backend import chat

# (题目, 标准答案)，共 20 题，答案均为数值
DATASET = [
    ("作业共 3 道题，分值之比为 2:3:5，总分 40，第三题多少分？", 20),
    ("课程共有 48 名学生，分成每组 6 人的小组，有一半的小组选了题目 A，选 A 的小组有多少个？", 4),
    ("一次测验满分 100，平均分是满分的 75%，小明比平均分高 12 分，小明多少分？", 87),
    ("实验课每次 90 分钟，一学期共 12 次，其中 2 次因放假取消，实际上课总时长多少分钟？", 900),
    ("助教每小时批改 12 份作业，批改了 3 小时后还剩 24 份，一共有多少份？", 60),
    ("班里男生人数是女生的 2/3，全班 45 人，女生多少人？", 27),
    ("一本教材原价 80 元，先打 8 折，再减 10 元，最后多少钱？", 54),
    ("小组 5 人各自负责的代码行数分别为 120、135、150、95、100，平均每人多少行？", 120),
    ("作业每迟交一天扣 2 分，满分 20 分，某同学原得 18 分，迟交 3 天，最终多少分？", 12),
    ("机房有 6 排电脑，每排 8 台，其中 5 台损坏，可用多少台？", 43),
    ("训练集有 1200 条样本，按 8:1:1 划分训练、验证、测试，验证集多少条？", 120),
    ("模型每个 epoch 耗时 7 分钟，训练了 5 个 epoch 后又额外训练 3 个 epoch，总共多少分钟？", 56),
    ("一本 240 页的书，第一天看了总页数的 1/4，第二天看了剩下的 1/3，还剩多少页？", 120),
    ("一件商品先涨价 20% 再降价 20%，原价 100 元，现价多少元？", 96),
    ("课程平时成绩占 30%，期末占 70%，某生平时 80 分、期末 90 分，总评多少分？", 87),
    ("报告厅每排 12 座，共 9 排，已有 85 人入座，还剩多少个空位？", 23),
    ("三个连续整数之和为 72，最大的数是多少？", 25),
    ("甲乙两人从相距 36 公里的两地相向而行，甲每小时 5 公里，乙每小时 4 公里，几小时后相遇？", 4),
    ("一个数的 3 倍加上 5 等于 38，这个数是多少？", 11),
    ("全班会 Python 的有 28 人，会 C++ 的有 20 人，两种都会的有 12 人，两种都不会的有 4 人，全班多少人？", 40),
]

# Few-shot CoT 的示例（与测试题不重复）
FEWSHOT = [
    ("一个文件夹里有 3 个子文件夹，每个子文件夹里有 14 个文件，其中 6 个文件已损坏，完好的文件有多少个？",
     "共有 3×14=42 个文件，完好的有 42−6=36 个。", 36),
    ("小李买了 2 本书，每本 35 元，付了 100 元，应找回多少元？",
     "2 本书共 2×35=70 元，找回 100−70=30 元。", 30),
]

SYSTEM = "你是《自然语言处理技术》课程的助教，擅长解答数学应用题。"

def build_messages(question: str, mode: str):
    """mode: direct / zero_cot / few_cot"""
    if mode == "direct":
        user = f"{question}\n只输出最终答案的数字，不要输出任何其他文字或单位。"
    elif mode == "zero_cot":
        user = f"{question}\n请一步一步思考，写出计算过程，最后一行以“答案：”开头，后面只写数字。"
    elif mode == "few_cot":
        shots = "\n\n".join(f"问题：{q}\n解答：{r}\n答案：{a}" for q, r, a in FEWSHOT)
        user = (f"请仿照下面的示例解题，先写解答过程，最后一行以“答案：”开头，后面只写数字。\n\n"
                f"{shots}\n\n问题：{question}\n解答：")
    else:
        raise ValueError(mode)
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def extract_answer(text: str):
    """从模型输出中抽取数值答案，抽取失败返回 None。"""
    m = re.findall(r"答案[：:]\s*\**\s*(-?[\d,]*\.?\d+)", text)
    s = m[-1] if m else None
    if s is None:                                    # 退路：取全文最后一个数字
        nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
        s = nums[-1] if nums else None
    if s is None:
        return None
    try:
        return float(s.replace(",", "").rstrip("."))
    except ValueError:
        return None

def is_correct(pred, gold) -> bool:
    return pred is not None and abs(pred - gold) < 1e-6

def run_eval(mode: str, limit: int | None = None, verbose: bool = True):
    data = DATASET[:limit] if limit else DATASET
    max_tokens = 16 if mode == "direct" else 400     # 直接回答只需要很短的输出
    right, wrong_cases = 0, []
    t0 = time.time()
    for q, gold in data:
        out = chat(build_messages(q, mode), temperature=0.0, max_tokens=max_tokens)
        pred = extract_answer(out)
        if is_correct(pred, gold):
            right += 1
        else:
            wrong_cases.append((q, gold, pred, out))
    acc, cost = right / len(data), time.time() - t0
    if verbose:
        print(f"[{mode:<8}] 准确率 {acc:.0%} ({right}/{len(data)})  耗时 {cost:.0f}s")
    return acc, wrong_cases