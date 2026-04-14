# main.py
import os
import json
import matplotlib.pyplot as plt
from init import CONFIG, PROMPTS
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
    # susceptibility = calculate_temperature_susceptibilitys(results, prompt_text)
    # update_json(CONFIG["MAIN_OUTPUT_PATH"], {"susceptibility_prompt": {str(k): v for k, v in susceptibility.items()}})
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
    # stability_analysis(prompt_id="wiki", introduction="", data_file=CONFIG["MAIN_OUTPUT_PATH"])
    
    # results = load_json("./results/origin.json")["two_nn_results"]
    # compute_susceptibility_and_order(results, "")

    # with open("./results/origin.json", "r") as f:
    #     data = json.load(f)
    # susc_dict = {float(k): v for k, v in data["susceptibility_prompt"].items()}
    
    # # 排序并提取数组
    # temps = sorted(susc_dict.keys())
    # susc_vals = [susc_dict[t] for t in temps]
    
    # # 执行拟合（可调整参数）
    # fit_result = fit_critical_exponent(
    #     temperatures=temps,
    #     susceptibilities=susc_vals,
    #     Tc_guess=1.4,        # 初始猜测临界温度
    #     fit_range=0.1,       # 拟合窗口宽度（Tc_guess ± fit_range）
    #     output_prefix="my_fit"
    # )
    