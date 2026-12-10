# llm_backend.py —— 统一的模型调用入口（本章后续代码都会 import 它）
import os

_local = {}   # 简单缓存，避免重复加载本地模型

def chat(messages, temperature=0.0, max_tokens=512) -> str:
    """messages: [{"role": "system"|"user"|"assistant", "content": str}, ...]
    环境变量 LLM_BACKEND=local（默认）或 api。"""
    if os.getenv("LLM_BACKEND", "local") == "api":
        # 兼容 OpenAI 接口的服务：OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL
        # openai>=1.0 的写法；SDK 接口随版本变化，请以官方文档为准
        from openai import OpenAI
        client = OpenAI(
            api_key=os.environ["OPENAI_API_KEY"],      # 密钥只从环境变量读取
            base_url=os.getenv("OPENAI_BASE_URL") or None,
        )
        resp = client.chat.completions.create(
            model=os.environ["OPENAI_MODEL"],           # 具体模型名请核实服务商文档
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return resp.choices[0].message.content

    # ---- 本地小模型 ----
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if "model" not in _local:
        name = os.getenv("LOCAL_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
        if torch.cuda.is_available():
            dev, dt = "cuda", torch.float16
        elif torch.backends.mps.is_available():
            dev, dt = "mps", torch.float16
        else:
            dev, dt = "cpu", torch.float32
        _local["tok"] = AutoTokenizer.from_pretrained(name)
        _local["model"] = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dt).to(dev)
        _local["dev"] = dev
    tok, model, dev = _local["tok"], _local["model"], _local["dev"]

    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(dev)
    gen_kwargs = dict(max_new_tokens=max_tokens, pad_token_id=tok.eos_token_id)
    if temperature > 0:
        gen_kwargs.update(do_sample=True, temperature=temperature)
    else:
        gen_kwargs.update(do_sample=False)
    with torch.no_grad():
        out = model.generate(**inputs, **gen_kwargs)
    return tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def _get_local():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if "model" not in _local:
        name = os.getenv("LOCAL_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
        if torch.cuda.is_available():
            dev, dt = "cuda", torch.float16
        elif torch.backends.mps.is_available():
            dev, dt = "mps", torch.float16
        else:
            dev, dt = "cpu", torch.float32
        _local["tok"] = AutoTokenizer.from_pretrained(name)
        _local["model"] = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dt).to(dev)
        _local["dev"] = dev
    return _local["tok"], _local["model"], _local["dev"]

def chat_n(messages, n=5, temperature=0.7, max_tokens=512) -> list[str]:
    """一次采样 n 条回复（用于 Self-Consistency）。temperature 必须大于 0。"""
    assert temperature > 0, "采样需要 temperature > 0"
    if os.getenv("LLM_BACKEND", "local") == "api":
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(n, 8)) as ex:      # 并发上限请按服务限流调整
            futs = [ex.submit(chat, messages, temperature, max_tokens) for _ in range(n)]
            return [f.result() for f in futs]
    import torch
    tok, model, dev = _get_local()
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(dev)
    with torch.no_grad():
        out = model.generate(**inputs, do_sample=True, temperature=temperature,
                             num_return_sequences=n, max_new_tokens=max_tokens,
                             pad_token_id=tok.eos_token_id)
    plen = inputs["input_ids"].shape[1]
    return [tok.decode(o[plen:], skip_special_tokens=True) for o in out]