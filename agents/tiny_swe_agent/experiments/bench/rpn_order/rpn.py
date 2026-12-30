import operator

OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}


def eval_rpn(tokens):
    """计算逆波兰表达式，如 ["3", "4", "-"] -> -1。"""
    stack = []
    for t in tokens:
        if t in OPS:
            a = stack.pop()
            b = stack.pop()
            stack.append(OPS[t](a, b))
        else:
            stack.append(float(t))
    return stack[0]
