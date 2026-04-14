# comparison.py
import os
import json
import matplotlib.pyplot as plt
import scienceplots
import numpy as np
from init import CONFIG, PROMPTS, API_MODEL_PATHS
from units import (
    generate_temperatures_1_2,
    collect_samples_basic,
    calculate_temperature_susceptibilitys,
    calculate_temperature_orderparameters,
    plot_order_parameter_trajectory,
    stability_analysis,
    fit_critical_exponent,
    analyze_intrinsic_dimension
)
plt.style.use(['science', 'no-latex'])
plt.rc('font', size=25, weight='bold')

def get_prompt_by_id(target_id):
    for p in PROMPTS:
        if p["id"] == target_id:
            return p["text"], p["id"]
    raise ValueError(f"未找到 id = {target_id} 的 prompt")

def save_json(data, path):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def update_json(path, update_dict):
    data = load_json(path) if os.path.exists(path) else {}
    data.update(update_dict)
    save_json(data, path)

def generate_original_data(prompt_text, temperatures):
    results = collect_samples_basic(prompt_text, temperatures, CONFIG["NUM_SAMPLES"])
    update_json(CONFIG["MAIN_OUTPUT_PATH"], {"results_prompt": results})
    return results

def compute_susceptibility_and_order(results, prompt_text):
    susceptibility = calculate_temperature_susceptibilitys(results, prompt_text)
    update_json(CONFIG["MAIN_OUTPUT_PATH"], {"susceptibility_prompt": {str(k): v for k, v in susceptibility.items()}})
    order_params = calculate_temperature_orderparameters(results, prompt_text)
    fig = plot_order_parameter_trajectory(order_params)
    fig.savefig(os.path.join(CONFIG["RESULTS_DIR"], "order_parameter.pdf"), bbox_inches='tight')
    plt.close(fig)
    return susceptibility

def run_original_analysis(prompt_id, prompt_text):
    stability_analysis(prompt_id, CONFIG["MAIN_OUTPUT_PATH"])
    data = load_json(CONFIG["MAIN_OUTPUT_PATH"])
    susc_dict = {float(k): v for k, v in data.get("susceptibility_prompt", {}).items()}
    if susc_dict:
        temps = sorted(susc_dict.keys())
        susc_vals = [susc_dict[t] for t in temps]
        fit_critical_exponent(temps, susc_vals, output_prefix="critical_fit")

def run_sampling_and_susceptibility(target_id="wiki"):
    prompt_text, prompt_id = get_prompt_by_id(target_id)
    temperatures = CONFIG["ORIGINAL_TEMPERATURES"]
    results = generate_original_data(prompt_text, temperatures)
    compute_susceptibility_and_order(results, prompt_text)
    run_original_analysis(prompt_id, prompt_text)

def generate_two_nn_data(prompt_text):
    temperatures = generate_temperatures_1_2()
    results = collect_samples_basic(prompt_text, temperatures, CONFIG["NUM_SAMPLES_PER_TEMP"])
    update_json(CONFIG["MAIN_OUTPUT_PATH"], {"two_nn_results": results})

def run_two_nn_pipeline(target_id="wiki"):
    prompt_text, _ = get_prompt_by_id(target_id)
    data_path = CONFIG["MAIN_OUTPUT_PATH"]
    need_generate = True
    if os.path.exists(data_path):
        existing = load_json(data_path)
        if "two_nn_results" in existing:
            need_generate = False
    if need_generate:
        generate_two_nn_data(prompt_text)
    analyze_intrinsic_dimension()

        
if __name__ == "__main__":
    # target = "wiki"
    # text, _ = get_prompt_by_id(target)
    # for idx in [1,2,3,4,0]:
    #     from init import CURRENT_ENDPOINT_INDEX
    #     CURRENT_ENDPOINT_INDEX = idx
    #     out = os.path.join(CONFIG["RESULTS_DIR"], f"prompts_{target}_model{idx}.json")
    #     CONFIG["MAIN_OUTPUT_PATH"] = out
    #     if os.path.exists(out) and load_json(out).get("results_prompt"):
    #         print(f"skip {idx}")
    #         continue
    #     generate_original_data(text, CONFIG["ORIGINAL_TEMPERATURES"])
    # print("done")
   
    # from transformers import AutoTokenizer

    # # ================== Tokenizer 全局缓存 ==================
    # TOKENIZER_CACHE = {}

    # def get_tokenizer(model_path):
    #     """获取缓存的 tokenizer，若不存在则加载并缓存"""
    #     if model_path not in TOKENIZER_CACHE:
    #         print(f"加载 tokenizer: {model_path}")
    #         TOKENIZER_CACHE[model_path] = AutoTokenizer.from_pretrained(model_path)
    #     return TOKENIZER_CACHE[model_path]

    # def count_tokens(text, model_path):
    #     """使用缓存 tokenizer 计算文本 token 数"""
    #     tokenizer = get_tokenizer(model_path)
    #     return len(tokenizer.encode(text))

    # # ================== 配置参数 ==================
    # MIN_TOKENS = 280                     # 最小合法 token 数
    # TARGET_ID = "wiki"                   # 使用的提示词 ID（保留以备后续扩展）

    # # 定义文件列表（相对于 RESULTS_DIR 的文件名）
    # file_names = [
    #     "prompts_wiki_32B.json",
    #     "prompts_wiki_1.7B.json",
    #     "prompts_wiki_4B.json",
    #     "prompts_wiki_8B.json",
    #     "prompts_wiki_14B.json",
        
    # ]

    # # 对应的图例标签
    # legend_labels = [
    #     "Qwen3-32B",
    #     "Qwen3-1.7B",
    #     "Qwen3-4B",
    #     "Qwen3-8B",
    #     "Qwen3-14B",
        
    # ]

    # # 对应的本地嵌入模型路径（用于 token 计数与后续磁化率计算）
    # model_paths = [
    #     API_MODEL_PATHS[0],    # 32B
    #     API_MODEL_PATHS[1],   # 1.7B
    #     API_MODEL_PATHS[2],   # 4B
    #     API_MODEL_PATHS[3],   # 8B
    #     API_MODEL_PATHS[4],   # 14B
        
    # ]

    # # 绘图样式
    # colors = plt.cm.tab10(np.linspace(0, 1, len(file_names)))
    # markers = ['o', 's', '^', 'D', 'v']

    # plt.figure(figsize=(10, 6))

    # # ================== 遍历每个模型的数据文件 ==================
    # for i, (fname, label, model_path) in enumerate(zip(file_names, legend_labels, model_paths)):
    #     file_path = os.path.join(CONFIG["RESULTS_DIR"], fname)
    #     if not os.path.exists(file_path):
    #         print(f"文件不存在: {file_path}，跳过")
    #         continue

    #     data = load_json(file_path)
    #     results_prompt = data.get("results_prompt")
    #     if not results_prompt:
    #         print(f"文件 {file_path} 中没有 'results_prompt' 字段，跳过")
    #         continue

    #     # ---------- 步骤1：过滤短文本 ----------
    #     filtered_results = []
    #     sample_counts = []
    #     print(f"\n处理 {label} 数据...")

    #     # 预先获取该模型对应的 tokenizer（通过缓存，只加载一次）
    #     tokenizer = get_tokenizer(model_path)

    #     for temp_data in results_prompt:
    #         temp = temp_data["temperature"]
    #         texts = temp_data["texts"]
    #         # # 保留 token 数 >= MIN_TOKENS 的文本
    #         valid_texts = [t for t in texts if len(tokenizer.encode(t)) >= MIN_TOKENS]
    #         filtered_results.append({"temperature": temp, "texts": valid_texts})
    #         sample_counts.append(len(valid_texts))

    #     min_samples = min(sample_counts)
    #     max_samples = max(sample_counts)
    #     print(f"  过滤前样本数：{len(results_prompt[0]['texts'])}/温度")
    #     print(f"  过滤后样本数范围：{min_samples} ~ {max_samples}")

    #     if min_samples < 1000:
    #         print(f"  警告：{label} 部分温度有效样本不足 1000，曲线可能波动较大")

    #     # ---------- 步骤2：平衡各温度样本数（截取至最小公共数量） ----------
    #     balanced_results = [
    #         {"temperature": td["temperature"], "texts": td["texts"][:min_samples]}
    #         for td in filtered_results
    #     ]

    #     # ---------- 步骤3：计算磁化率 ----------
    #     print(f"  正在计算磁化率（使用嵌入模型 {os.path.basename(model_path)}）...")
    #     suscept = calculate_temperature_susceptibilitys(
    #         balanced_results,
    #         introduction="",
    #         model_path=model_path
    #     )

    #     # ---------- 步骤4：提取数据并绘图 ----------
    #     temps_all = sorted(suscept.keys())
    #     temps = [t for t in temps_all if t >= 0.6]
    #     susc_vals = [suscept[t] for t in temps]

    #     plt.plot(temps, susc_vals,
    #              marker=markers[i % len(markers)], markersize=4, linewidth=1.5,
    #              label=label, color=colors[i])

    # # ================== 完成绘图 ==================
    # plt.xlabel("Temperature")
    # plt.ylabel("Susceptibility")
    # plt.xlim(left=0)
    # plt.legend()
    # plt.grid(True, alpha=0.3)
    # plt.tight_layout()
    # output_path = os.path.join(CONFIG["RESULTS_DIR"], "susceptibility_comparison_filtered.pdf")
    # plt.savefig(output_path, bbox_inches='tight')
    # print(f"\n图片已保存至: {output_path}")
    # plt.show()

    import numpy as np
    import matplotlib.pyplot as plt
    from init import CONFIG, API_MODEL_PATHS
    from units import analyze_intrinsic_dimensions, Embed

    file_names = [
        "prompts_wiki_32B.json",
        "prompts_wiki_1.7B.json",
        "prompts_wiki_4B.json",
        "prompts_wiki_8B.json",
        "prompts_wiki_14B.json",
    ]
    legend_labels = [
        "Qwen3-32B",
        "Qwen3-1.7B",
        "Qwen3-4B",
        "Qwen3-8B",
        "Qwen3-14B",
    ]
    model_paths = API_MODEL_PATHS

    all_results = {}

    for fname, label, embed_path in zip(file_names, legend_labels, model_paths):
        file_path = os.path.join(CONFIG["RESULTS_DIR"], fname)
        if not os.path.exists(file_path):
            print(f"文件不存在: {file_path}，跳过")
            continue

        embedder = Embed(model_path=embed_path, device=CONFIG["DEVICE"])
        print(f"\n处理模型: {label}")
        temps, ids, stds = analyze_intrinsic_dimensions(
            data_path=file_path,
            embedder=embedder,
            plot=True,
            model_label=label.replace('-', '_')
        )
        if temps is not None:
            all_results[label] = (np.array(temps), np.array(ids), np.array(stds))
        else:
            print(f"模型 {label} 无有效数据，跳过")

    if all_results:
        plt.figure(figsize=(10, 6))
        
        colors = plt.cm.tab10(np.linspace(0, 1, len(all_results)))
        markers = ['o', 's', '^', 'D', 'v']
        for i, (label, (temps, ids, stds)) in enumerate(all_results.items()):
            plt.errorbar(temps, ids, yerr=stds,
                         marker=markers[i % len(markers)], markersize=5,
                         linewidth=1.5, capsize=3,
                         label=label, color=colors[i])
        plt.xlabel("Temperature")
        plt.ylabel("Intrinsic Dimension")
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        output_path = os.path.join(CONFIG["RESULTS_DIR"], "intrinsic_dimension_comparison.pdf")
        plt.savefig(output_path, bbox_inches='tight')
        print(f"\n对比图已保存至: {output_path}")
        plt.show()
    else:
        print("没有可用的对比数据。")