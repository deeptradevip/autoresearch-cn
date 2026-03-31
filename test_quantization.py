"""
AI 对话玩具 — 模型量化测试脚本

测试流程：
1. 加载小模型（Gemma / Qwen）
2. 测试基础对话质量
3. 应用 INT4 权重量化
4. 集成 TurboQuant KV Cache 压缩
5. 对比各阶段的内存、速度、对话质量

使用方法：
    uv run test_quantization.py --model gemma-1b          # 测试 Gemma 3 1B
    uv run test_quantization.py --model qwen-1.5b         # 测试 Qwen2.5-1.5B
    uv run test_quantization.py --model qwen-0.5b         # 测试 Qwen2.5-0.5B
    uv run test_quantization.py --model gemma-1b --quantize int4   # INT4 量化测试
    uv run test_quantization.py --model gemma-1b --turboquant      # TurboQuant KV Cache
    uv run test_quantization.py --model gemma-1b --all              # 全部测试
"""

import argparse
import time
import sys
import os
import json

import torch

# ---------------------------------------------------------------------------
# 模型配置
# ---------------------------------------------------------------------------
MODEL_CONFIGS = {
    "gemma-1b": {
        "name": "google/gemma-3-1b-it",
        "description": "Gemma 3 1B Instruct — Google 官方小模型",
    },
    "gemma-1b-qat": {
        "name": "google/gemma-3-1b-it-qat-q4_0-gguf",
        "description": "Gemma 3 1B QAT INT4 — Google 官方量化版",
    },
    "qwen-0.5b": {
        "name": "Qwen/Qwen2.5-0.5B-Instruct",
        "description": "Qwen2.5 0.5B Instruct — 中文能力强的超小模型",
    },
    "qwen-1.5b": {
        "name": "Qwen/Qwen2.5-1.5B-Instruct",
        "description": "Qwen2.5 1.5B Instruct — 中文能力优秀",
    },
}

# ---------------------------------------------------------------------------
# 中文对话测试集
# ---------------------------------------------------------------------------
TEST_PROMPTS = [
    # 基础对话
    "你好！你叫什么名字？",
    "今天天气真好，你觉得呢？",
    # 知识问答
    "请用简单的话解释一下什么是人工智能。",
    "地球到月球有多远？",
    # 创意对话（适合玩具场景）
    "给我讲一个简短的睡前故事吧。",
    "我今天心情不好，你能安慰我一下吗？",
    # 角色扮演（玩具场景）
    "假装你是一只可爱的小猫，跟我打个招呼。",
    "我们来玩猜谜游戏吧，你出一个谜语。",
]


def get_gpu_memory_mb():
    """获取当前 GPU 显存使用量（MB）"""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1024 / 1024
    return 0.0


def get_peak_gpu_memory_mb():
    """获取 GPU 峰值显存（MB）"""
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1024 / 1024
    return 0.0


def load_model_transformers(model_name, quantize=None):
    """用 transformers 加载模型"""
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    print(f"\n{'='*60}")
    print(f"加载模型: {model_name}")
    print(f"量化方式: {quantize or '无 (FP16/BF16)'}")
    print(f"{'='*60}")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    mem_before = get_gpu_memory_mb()
    t0 = time.time()

    # 量化配置
    quantization_config = None
    if quantize == "int4":
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
    elif quantize == "int8":
        quantization_config = BitsAndBytesConfig(load_in_8bit=True)

    # 加载分词器
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    # 加载模型
    model_kwargs = {
        "trust_remote_code": True,
        "device_map": "auto",
    }
    if quantization_config:
        model_kwargs["quantization_config"] = quantization_config
    else:
        model_kwargs["torch_dtype"] = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)

    load_time = time.time() - t0
    mem_after = get_gpu_memory_mb()

    print(f"加载耗时: {load_time:.1f}s")
    print(f"模型显存: {mem_after - mem_before:.1f} MB")
    print(f"模型参数: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

    return model, tokenizer


def test_chat(model, tokenizer, prompts, max_new_tokens=128):
    """测试对话质量和速度"""
    print(f"\n{'='*60}")
    print("开始对话测试")
    print(f"{'='*60}")

    results = []
    total_tokens = 0
    total_time = 0.0

    for i, prompt in enumerate(prompts):
        print(f"\n--- 测试 {i+1}/{len(prompts)} ---")
        print(f"用户: {prompt}")

        # 构造对话格式
        messages = [{"role": "user", "content": prompt}]

        # 尝试使用 chat template
        if hasattr(tokenizer, "apply_chat_template"):
            input_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            input_text = prompt

        inputs = tokenizer(input_text, return_tensors="pt")
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        t0 = time.time()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.1,
            )
        gen_time = time.time() - t0

        # 解码输出
        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        response = tokenizer.decode(new_tokens, skip_special_tokens=True)
        num_tokens = len(new_tokens)
        tokens_per_sec = num_tokens / gen_time if gen_time > 0 else 0

        print(f"助手: {response}")
        print(f"[{num_tokens} tokens, {gen_time:.2f}s, {tokens_per_sec:.1f} tok/s, "
              f"峰值显存: {get_peak_gpu_memory_mb():.0f} MB]")

        total_tokens += num_tokens
        total_time += gen_time

        results.append({
            "prompt": prompt,
            "response": response,
            "num_tokens": num_tokens,
            "time_seconds": round(gen_time, 2),
            "tokens_per_sec": round(tokens_per_sec, 1),
            "peak_memory_mb": round(get_peak_gpu_memory_mb(), 0),
        })

    # 汇总
    avg_tps = total_tokens / total_time if total_time > 0 else 0
    print(f"\n{'='*60}")
    print("测试汇总")
    print(f"{'='*60}")
    print(f"总 tokens: {total_tokens}")
    print(f"总耗时: {total_time:.1f}s")
    print(f"平均速度: {avg_tps:.1f} tok/s")
    print(f"峰值显存: {get_peak_gpu_memory_mb():.0f} MB")

    return results


def test_turboquant(model, tokenizer, prompts):
    """测试 TurboQuant KV Cache 压缩"""
    print(f"\n{'='*60}")
    print("TurboQuant KV Cache 压缩测试")
    print(f"{'='*60}")

    try:
        import turboquant
        print(f"turboquant 版本: {turboquant.__version__}")
    except ImportError:
        print("turboquant 未安装。请运行：")
        print("  pip install turboquant")
        print("\n跳过 TurboQuant 测试。")
        return None

    # TODO: 集成 turboquant 进行 KV Cache 压缩测试
    # 具体 API 取决于选用的社区实现
    print("TurboQuant 集成测试 — 待实现")
    print("推荐使用: pip install turboquant (back2matching/turboquant)")
    print("或: hackimov/turboquant-kv (支持更多架构)")
    return None


def save_results(results, model_name, quantize, output_dir="results"):
    """保存测试结果"""
    os.makedirs(output_dir, exist_ok=True)
    tag = model_name.replace("/", "_")
    if quantize:
        tag += f"_{quantize}"
    filename = os.path.join(output_dir, f"chat_test_{tag}.json")
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存: {filename}")


def main():
    parser = argparse.ArgumentParser(description="AI 对话玩具 — 模型量化测试")
    parser.add_argument(
        "--model",
        choices=list(MODEL_CONFIGS.keys()),
        default="qwen-1.5b",
        help="选择测试模型",
    )
    parser.add_argument(
        "--quantize",
        choices=["int4", "int8"],
        default=None,
        help="权重量化方式",
    )
    parser.add_argument(
        "--turboquant",
        action="store_true",
        help="启用 TurboQuant KV Cache 压缩",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="运行全部测试（原始 + INT4 + TurboQuant）",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=128,
        help="每次回复最大 token 数",
    )
    args = parser.parse_args()

    config = MODEL_CONFIGS[args.model]
    print(f"模型: {config['description']}")
    print(f"HuggingFace ID: {config['name']}")
    print(f"设备: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"总显存: {torch.cuda.get_device_properties(0).total_mem / 1024**3:.1f} GB")

    if args.all:
        # 全部测试流程
        print("\n" + "=" * 60)
        print("Phase 1: 原始模型 (BF16)")
        print("=" * 60)
        model, tokenizer = load_model_transformers(config["name"])
        results_fp16 = test_chat(model, tokenizer, TEST_PROMPTS, args.max_tokens)
        save_results(results_fp16, config["name"], "bf16")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print("\n" + "=" * 60)
        print("Phase 2: INT4 量化")
        print("=" * 60)
        model, tokenizer = load_model_transformers(config["name"], quantize="int4")
        results_int4 = test_chat(model, tokenizer, TEST_PROMPTS, args.max_tokens)
        save_results(results_int4, config["name"], "int4")

        print("\n" + "=" * 60)
        print("Phase 3: INT4 + TurboQuant KV Cache")
        print("=" * 60)
        test_turboquant(model, tokenizer, TEST_PROMPTS)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        # 单项测试
        model, tokenizer = load_model_transformers(config["name"], quantize=args.quantize)
        results = test_chat(model, tokenizer, TEST_PROMPTS, args.max_tokens)
        save_results(results, config["name"], args.quantize or "original")

        if args.turboquant:
            test_turboquant(model, tokenizer, TEST_PROMPTS)


if __name__ == "__main__":
    main()
