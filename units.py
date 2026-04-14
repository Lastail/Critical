# units.py
import os
import json
import threading
import concurrent.futures
from tqdm import tqdm
from openai import OpenAI
import torch
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModel
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from scipy.optimize import curve_fit
import scienceplots
import matplotlib.ticker as ticker
import httpx
import time

plt.style.use(['science', 'no-latex'])
plt.rc('font', size=25, weight='bold')

from init import CONFIG, GLOBAL_API_ENDPOINTS, CURRENT_ENDPOINT_INDEX, API_MODEL_PATHS, API_MODEL_NAMES

# ==================== 全局模型单例 ====================
_EMBEDDER_INSTANCE = None
_SUSCEPTIBILITY_INSTANCE = None

def get_embedder(model_path=None, device=None):
    """获取全局唯一的 Embed 实例"""
    global _EMBEDDER_INSTANCE
    if _EMBEDDER_INSTANCE is None:
        _EMBEDDER_INSTANCE = Embed(model_path, device)
    return _EMBEDDER_INSTANCE

def get_susceptibility_analyzer(model_path=None, device=None):
    """获取全局唯一的 Embedsusceptibility 实例"""
    global _SUSCEPTIBILITY_INSTANCE
    if _SUSCEPTIBILITY_INSTANCE is None:
        _SUSCEPTIBILITY_INSTANCE = Embedsusceptibility(model_path, device)
    return _SUSCEPTIBILITY_INSTANCE
    
# ==================== 第一部分：大模型文本生成（通用） ====================
# 全局客户端缓存
_openai_clients = {}

def get_client_and_model():
    base_url = GLOBAL_API_ENDPOINTS[CURRENT_ENDPOINT_INDEX]
    model_name = API_MODEL_NAMES[CURRENT_ENDPOINT_INDEX]   # 确保已定义
    if base_url not in _openai_clients:
        # 限制连接池大小，防止文件描述符爆炸
        http_client = httpx.Client(
            limits=httpx.Limits(max_connections=50, max_keepalive_connections=20)
        )
        _openai_clients[base_url] = OpenAI(
            base_url=base_url,
            api_key=CONFIG["API_KEY"],
            http_client=http_client
        )
    return _openai_clients[base_url], model_name
    
def count_tokens(text, model_path=None):
    """计算单个文本的 token 数量"""
    if model_path is None:
        model_path = API_MODEL_PATHS[0]  # 使用默认模型路径
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    return len(tokenizer.encode(text))
    
def generate_text(prompt, temperature):
    client, model_name = get_client_and_model()   # 复用客户端
    collected_text = ""
    total_tokens = 0
    attempts = 0
    backoff = 0.01

    while total_tokens < CONFIG["MAX_TOKENS"] and attempts < CONFIG["MAX_ATTEMPTS"]:
        try:
            completion = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=CONFIG["MAX_TOKENS"],
                temperature=temperature,
                extra_body={"chat_template_kwargs": {"enable_thinking": CONFIG["THINKING_ENABLED"]}}
            )
            collected_text = completion.choices[0].message.content
            total_tokens = completion.usage.completion_tokens
        except Exception as e:
            attempts += 1
            print(f"生成失败（温度 {temperature}，尝试 {attempts} 次）: {e}")
            if "Connection error" in str(e) or "timeout" in str(e).lower():
                time.sleep(backoff)
                backoff = min(backoff * 2, 60)
            else:
                time.sleep(1)
    return collected_text

def collect_samples_basic(prompt_text, temperatures, samples_per_temp):
    """
    基础采样函数：为每个温度生成指定数量的文本
    返回格式：[{"temperature": t, "texts": [text1, text2, ...]}, ...]
    """
    all_results = []
    for temp in temperatures:
        texts = []
        tasks = [prompt_text] * samples_per_temp
        with concurrent.futures.ThreadPoolExecutor(max_workers=CONFIG["MAX_WORKERS"]) as executor:
            future_to_idx = [executor.submit(generate_text, task, temp) for task in tasks]
            with tqdm(total=samples_per_temp, desc=f"温度 {temp}") as pbar:
                for future in concurrent.futures.as_completed(future_to_idx):
                    texts.append(future.result())
                    pbar.update(1)
        all_results.append({"temperature": temp, "texts": texts})
    return all_results

def generate_temperatures_1_2():
    """生成区间 (1,2) 内的温度点，步长 0.025，不包含端点"""
    temps = []
    start = 1.0125
    step = 0.025
    while start < 2.0 - 1e-12:
        temps.append(round(start, 4))
        start += step
    return temps

# ==================== 第二部分：嵌入向量计算类（使用本地模型） ====================
class Embed:
    def __init__(self, model_path=None, device=None):
        if model_path is None:
            # 默认使用第一个模型路径作为嵌入模型（可根据需要修改）
            model_path = API_MODEL_PATHS[0]
        if device is None:
            device = CONFIG["DEVICE"]
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModel.from_pretrained(model_path, torch_dtype=torch.float16).to(self.device)
        torch.set_grad_enabled(False)
        self.lock = threading.Lock()

    def get_vec(self, texts, instruction="", max_tokens=CONFIG["TOKENS"]):
        """返回 (n_texts, hidden_dim) 的句子向量（平均池化）"""
        with self.lock:
            vectors = []
            for text in texts:
                input_text = f"{instruction}{text}" if instruction else text
                inputs = self.tokenizer(input_text, return_tensors="pt")
                input_ids = inputs["input_ids"].to(self.device, dtype=torch.long)
                with torch.no_grad():
                    embeddings = self.model.embed_tokens(input_ids)
                embeddings = embeddings.to(torch.float32)[0][:max_tokens, :]
                sentence_vec = embeddings.mean(dim=0).cpu().numpy()
                vectors.append(sentence_vec)
            return np.array(vectors)

# ==================== 第三部分：磁化率、序参量等分析 ====================
class Embedsusceptibility:
    def __init__(self, model_path=None, device=None):
        if model_path is None:
            model_path = API_MODEL_PATHS[0]
        if device is None:
            device = CONFIG["DEVICE"]
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModel.from_pretrained(model_path, torch_dtype=torch.float16).to(self.device)
        torch.set_grad_enabled(False)
        self.lock = threading.Lock()

    def calculate_susceptibility(self, texts, instruction="", max_tokens=CONFIG["TOKENS"]):
        with self.lock:
            n_samples = len(texts)
            if n_samples == 0:
                return 0.0
            sum_emb = None
            sum_sq_diag = 0.0
            for text in texts:
                input_text = f"{instruction}{text}" if instruction else text
                inputs = self.tokenizer(input_text, return_tensors="pt")
                input_ids = inputs["input_ids"].to(self.device, dtype=torch.long)
                with torch.no_grad():
                    emb = self.model.embed_tokens(input_ids)
                emb = emb.to(torch.float32)[0][:max_tokens, :]
                dot_self = torch.mm(emb, emb.t()).sum().item()
                sum_sq_diag += dot_self / max_tokens
                emb_sum = emb.sum(dim=0)
                if sum_emb is None:
                    sum_emb = emb_sum
                else:
                    sum_emb += emb_sum
            avg_emb = sum_emb / n_samples
            dot_avg = torch.dot(avg_emb, avg_emb).item() / max_tokens
            sus1 = sum_sq_diag / n_samples
            return sus1 - dot_avg

    def calculate_orderparameter(self, texts, instruction="", max_tokens=CONFIG["TOKENS"]):
        with self.lock:
            all_norm = []
            for text in texts:
                input_text = f"{instruction}{text}" if instruction else text
                inputs = self.tokenizer(input_text, return_tensors="pt")
                input_ids = inputs["input_ids"].to(self.device, dtype=torch.long)
                with torch.no_grad():
                    emb = self.model.embed_tokens(input_ids)
                emb = emb.to(torch.float32)[0][:max_tokens, :]
                norm_emb = torch.nn.functional.normalize(emb, p=2, dim=1)
                all_norm.append(norm_emb)
            avg_emb = torch.stack(all_norm, dim=0).mean(dim=0)
            return avg_emb.mean(dim=0)
# class Embedsusceptibility:
#     def __init__(self, model_path=None, device=None):
#         if model_path is None:
#             model_path = API_MODEL_PATHS[0]
#         if device is None:
#             device = CONFIG["DEVICE"]
#         self.device = device
#         self.tokenizer = AutoTokenizer.from_pretrained(model_path)
#         self.model = AutoModel.from_pretrained(model_path, torch_dtype=torch.float16).to(self.device)
#         torch.set_grad_enabled(False)
#         self.lock = threading.Lock()

#     def calculate_susceptibility(self, texts, instruction="", max_tokens=CONFIG["TOKENS"]):
#         with self.lock:
#             all_embeds = []
#             sus1 = 0.0
#             for text in texts:
#                 input_text = f"{instruction}{text}" if instruction else text
#                 inputs = self.tokenizer(input_text, return_tensors="pt")
#                 input_ids = inputs["input_ids"].to(self.device, dtype=torch.long)
#                 with torch.no_grad():
#                     emb = self.model.embed_tokens(input_ids)
#                 emb = emb.to(torch.float32)[0][:max_tokens, :]
#                 norm_emb = emb
#                 dot = torch.mm(norm_emb, norm_emb.t())
#                 sus1 += dot.sum().item() / max_tokens
#                 all_embeds.append(emb)
#             sus1 /= len(texts)
#             avg_emb = torch.stack(all_embeds, dim=0).mean(dim=0)
#             dot_avg = torch.mm(avg_emb, avg_emb.t())
#             sus2 = dot_avg.sum().item() / max_tokens
#             return sus1 - sus2

#     def calculate_orderparameter(self, texts, instruction=""):
#         with self.lock:
#             all_norm = []
#             for text in texts:
#                 input_text = f"{instruction}{text}" if instruction else text
#                 inputs = self.tokenizer(input_text, return_tensors="pt")
#                 input_ids = inputs["input_ids"].to(self.device, dtype=torch.long)
#                 with torch.no_grad():
#                     emb = self.model.embed_tokens(input_ids)
#                 emb = emb.to(torch.float32)[0][:500, :]
#                 norm_emb = torch.nn.functional.normalize(emb, p=2, dim=1)
#                 all_norm.append(norm_emb)
#             avg_emb = torch.stack(all_norm, dim=0).mean(dim=0)
#             return avg_emb.mean(dim=0)

def calculate_temperature_susceptibilitys(temperature_results, introduction="", model_path=None, **kwargs):
    analyzer = Embedsusceptibility(model_path)   # 新建实例
    suscept = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=CONFIG["MAX_WORKERS"]) as executor:
        future_to_temp = {executor.submit(analyzer.calculate_susceptibility, td["texts"], introduction, **kwargs): td["temperature"] for td in temperature_results}
        with tqdm(total=len(temperature_results), desc="计算磁化率") as pbar:
            for future in concurrent.futures.as_completed(future_to_temp):
                temp = future_to_temp[future]
                suscept[temp] = future.result()
                pbar.update(1)
    del analyzer  # 显式释放
    torch.cuda.empty_cache()  # 清理缓存
    return suscept

def calculate_temperature_orderparameters(temperature_results, introduction=""):
    """计算每个温度下的序参量（平均嵌入向量的均值）"""
    analyzer = Embedsusceptibility()
    order = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=CONFIG["MAX_WORKERS"]) as executor:
        future_to_temp = {executor.submit(analyzer.calculate_orderparameter, td["texts"], introduction): td["temperature"] for td in temperature_results}
        with tqdm(total=len(temperature_results), desc="计算序参量") as pbar:
            for future in concurrent.futures.as_completed(future_to_temp):
                temp = future_to_temp[future]
                order[temp] = future.result()
                pbar.update(1)
    return order

def plot_order_parameter_trajectory(order_parameters):
    """绘制序参量的PCA轨迹（左图）和模长及主成分随温度变化（右图），分别保存为两个独立文件"""
    temps = sorted([t for t in order_parameters.keys() if order_parameters[t] is not None])
    if not temps:
        raise ValueError("没有有效的序参量数据")
    vectors = []
    for t in temps:
        v = order_parameters[t]
        if hasattr(v, 'cpu'):
            v = v.cpu().numpy()
        vectors.append(v)
    X = np.array(vectors)
    temps_arr = np.array(temps)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    n_comp = min(3, X.shape[1])
    pca = PCA(n_components=n_comp)
    X_pca = pca.fit_transform(X_scaled)

    # ----- 图1：PCA 投影（二维散点+轨迹）-----
    fig1, ax1 = plt.subplots(figsize=(7, 6))
    sc = ax1.scatter(X_pca[:,0], X_pca[:,1], c=temps_arr, cmap='coolwarm', s=80, alpha=0.8, edgecolor='k')
    ax1.plot(X_pca[:,0], X_pca[:,1], 'k-', alpha=0.4)
    ax1.scatter(X_pca[0,0], X_pca[0,1], s=150, facecolors='none', edgecolors='green', linewidth=3, label=f'T={temps[0]:.2f}')
    ax1.scatter(X_pca[-1,0], X_pca[-1,1], s=150, facecolors='none', edgecolors='red', linewidth=3, label=f'T={temps[-1]:.2f}')
    ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
    ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
    # 不设置标题
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    plt.colorbar(sc, ax=ax1, label='Temperature')
    plt.tight_layout()
    plt.savefig(os.path.join(CONFIG["RESULTS_DIR"], "order_parameter_pca.pdf"), bbox_inches='tight')
    plt.close(fig1)

    # ----- 图2：模长和主成分随温度变化 -----
    fig2, ax2 = plt.subplots(figsize=(9, 6))
    ax3 = ax2.twinx()
    mags = [np.linalg.norm(v) for v in vectors]
    line1, = ax2.plot(temps, mags, 'b-o', linewidth=2, markersize=6, markerfacecolor='white', markeredgewidth=2, label='Order Parameter Magnitude')
    ax2.set_xlabel('Temperature')
    ax2.set_ylabel('Magnitude', color='b')
    ax2.tick_params(axis='y', labelcolor='b')
    ax2.grid(True, alpha=0.3)
    lines_pc = []
    for i in range(min(3, X_pca.shape[1])):
        l, = ax3.plot(temps, X_pca[:,i], 'o-', linewidth=2, markersize=4, label=f'PC{i+1} ({pca.explained_variance_ratio_[i]:.1%})')
        lines_pc.append(l)
    ax3.set_ylabel('Principal Component Value', color='k')
    ax3.tick_params(axis='y', labelcolor='k')
    handles = [line1] + lines_pc
    labels = ['Magnitude'] + [f'PC{i+1}' for i in range(min(3, X_pca.shape[1]))]
    ax3.legend(handles, labels, loc='upper right')
    # 不设置标题
    plt.tight_layout()
    plt.savefig(os.path.join(CONFIG["RESULTS_DIR"], "order_parameter_magnitude.pdf"), bbox_inches='tight')
    plt.close(fig2)

    return fig1, fig2  

def stability_analysis(prompt_id, introduction, data_file=None, ensemble_sizes=None):
    """分析磁化率对不同系综大小和文本长度的稳定性，保存两张独立图片"""
    if data_file is None:
        data_file = CONFIG["MAIN_OUTPUT_PATH"]
    if ensemble_sizes is None:
        ensemble_sizes = [2, 100, 200, 500, 1000]
    text_lengths = [100, 150, 200, 250, 300]
    if not os.path.exists(data_file):
        print(f"数据文件 {data_file} 不存在")
        return
    with open(data_file, 'r') as f:
        data = json.load(f)
    results1 = data["two_nn_results"][:40]
    if not results1:
        print("数据格式错误")
        return

    # ---------- 不同系综大小（样本数） ----------
    decomposed = {}
    for size in ensemble_sizes:
        size_res = []
        for td in results1:
            size_res.append({"temperature": td["temperature"], "texts": td["texts"][:size]})
        decomposed[size] = size_res
    susc_size = {}
    for size in ensemble_sizes:
        susc_size[size] = calculate_temperature_susceptibilitys(decomposed[size], introduction)

    # ---------- 不同文本长度 ----------
    fixed_res = [{"temperature": td["temperature"], "texts": td["texts"]} for td in results1]
    susc_len = {}
    for length in text_lengths:
        susc_len[length] = calculate_temperature_susceptibilitys(fixed_res, introduction, max_tokens=length)

    # 获取温度点（所有子图共用）
    temps = sorted(susc_len[text_lengths[0]].keys())

    # ----- 图1：不同文本长度 -----
    fig1, ax1 = plt.subplots(figsize=(9, 6))
    colors = plt.cm.viridis(np.linspace(0, 1, len(text_lengths)))
    markers = ['o', 's', '^', 'd', 'v']
    for idx, length in enumerate(text_lengths):
        vals = [susc_len[length][t] for t in temps]
        ax1.plot(temps, vals, marker=markers[idx], label=f'{length} tokens', color=colors[idx])
    ax1.set_xlabel('Temperature')
    ax1.set_ylabel('Susceptibility')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    # 设置 x 轴刻度间隔为 2
    ax1.xaxis.set_major_locator(ticker.MultipleLocator(2))
    # 可选：设置 x 轴范围，使图形更紧凑
    ax1.set_xlim(min(temps), max(temps))
    plt.tight_layout()
    plt.savefig(os.path.join(CONFIG["RESULTS_DIR"], "stability_analysis_length.pdf"), bbox_inches='tight')
    plt.close(fig1)

    # ----- 图2：不同系综大小（样本数） -----
    fig2, ax2 = plt.subplots(figsize=(9, 6))
    for idx, size in enumerate(ensemble_sizes):
        vals = [susc_size[size][t] for t in temps]
        # 使用取模避免颜色索引越界（虽然目前两者长度相同，但保留安全性）
        ax2.plot(temps, vals, marker=markers[idx % len(markers)], label=f'{size} samples', color=colors[idx % len(colors)])
    ax2.set_xlabel('Temperature')
    ax2.set_ylabel('Susceptibility')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    # 设置 x 轴刻度间隔为 2
    ax2.xaxis.set_major_locator(ticker.MultipleLocator(2))
    ax2.set_xlim(min(temps), max(temps))
    plt.tight_layout()
    plt.savefig(os.path.join(CONFIG["RESULTS_DIR"], "stability_analysis_ensemble.pdf"), bbox_inches='tight')
    plt.close(fig2)

def fit_critical_exponent(temperatures, susceptibilities, Tc_guess=1.4, fit_range=0.5, output_prefix='fit'):
    """
    拟合临界指数 γ 和临界温度 Tc，并绘制诊断图表。
    
    参数:
        temperatures (list/array): 温度序列
        susceptibilities (list/array): 磁化率序列
        Tc_guess (float): Tc 初始猜测值
        fit_range (float): 拟合区间半径
        output_prefix (str): 输出图片文件名前缀
    
    返回:
        dict: 包含拟合参数及统计量的字典，若失败则返回 False
    """
    T = np.array(temperatures, dtype=np.float64)
    X = np.array(susceptibilities, dtype=np.float64)

    # 确保所有值为正（避免对数问题）
    X_positive = X.copy()
    X_min = np.min(X_positive)
    if X_min <= 0:
        X_positive = X_positive - X_min + 0.001

    # 非对称临界幂律
    def critical_law_asymmetric(T, A_above, A_below, Tc, gamma, B_above, B_below):
        result = np.zeros_like(T)
        mask_above = T > Tc
        if np.any(mask_above):
            diff = T[mask_above] - Tc
            diff = np.maximum(diff, 1e-6)
            result[mask_above] = A_above * diff ** (-gamma) + B_above
        mask_below = T < Tc
        if np.any(mask_below):
            diff = Tc - T[mask_below]
            diff = np.maximum(diff, 1e-6)
            result[mask_below] = A_below * diff ** (-gamma) + B_below
        mask_equal = np.abs(T - Tc) < 1e-10
        if np.any(mask_equal):
            result[mask_equal] = 0.5 * (A_above + A_below) * (1e-6) ** (-gamma) + 0.5 * (B_above + B_below)
        return result

    # 选择拟合区间
    mask_above = (T > Tc_guess) & (T < Tc_guess + fit_range)
    mask_below = (T > Tc_guess - fit_range) & (T < Tc_guess)
    mask_combined = (T > Tc_guess - fit_range) & (T < Tc_guess + fit_range)

    n_above = np.sum(mask_above)
    n_below = np.sum(mask_below)

    if n_above < 3 or n_below < 3:
        print(f"警告：一侧数据点不足 (above: {n_above}, below: {n_below})")
        return False

    T_fit = T[mask_combined]
    X_fit = X_positive[mask_combined]
    N_fit = len(T_fit)

    T_above = T[mask_above]
    X_above = X_positive[mask_above]
    T_below = T[mask_below]
    X_below = X_positive[mask_below]

    # 初始猜测
    A_above_guess = (np.max(X_above) - np.min(X_above)) * 0.5
    A_below_guess = (np.max(X_below) - np.min(X_below)) * 0.5
    gamma_guess = 1.0
    B_above_guess = np.min(X_above)
    B_below_guess = np.min(X_below)

    initial_guess = [A_above_guess, A_below_guess, Tc_guess, gamma_guess, B_above_guess, B_below_guess]

    # 参数边界
    bounds = ([0.001, 0.001, Tc_guess - fit_range, 0.1, -np.inf, -np.inf],
              [np.inf, np.inf, Tc_guess + fit_range, 10.0, np.inf, np.inf])

    try:
        popt, pcov = curve_fit(critical_law_asymmetric, T_fit, X_fit,
                               p0=initial_guess, bounds=bounds, maxfev=10000)

        A_above, A_below, Tc_fit, gamma_fit, B_above, B_below = popt
        perr = np.sqrt(np.diag(pcov))
        A_above_err, A_below_err, Tc_err, gamma_err, B_above_err, B_below_err = perr

        fitted = critical_law_asymmetric(T_fit, *popt)
        residuals = X_fit - fitted

        chi2 = np.sum(residuals**2)
        dof = N_fit - 6
        reduced_chi2 = chi2 / dof if dof > 0 else np.nan

        ss_tot = np.sum((X_fit - np.mean(X_fit))**2)
        r2 = 1 - (chi2 / ss_tot) if ss_tot != 0 else 0

        # 图1：主拟合图
        fig1 = plt.figure(figsize=(6, 5))
        ax1 = fig1.add_subplot(111)
        ax1.scatter(T, X, alpha=0.7, s=20, label="Data", color='blue')
        ax1.axvspan(Tc_guess - fit_range, Tc_guess + fit_range, alpha=0.1, color='gray', label='Fit region')
        T_smooth = np.linspace(np.min(T_fit), np.max(T_fit), 200)
        X_smooth = critical_law_asymmetric(T_smooth, *popt)
        ax1.plot(T_smooth, X_smooth, 'r-', linewidth=2, label=f'Fit, γ={gamma_fit:.3f}')
        ax1.axvline(x=Tc_fit, color='green', linestyle='--', alpha=0.7, label=f'Tc = {Tc_fit:.3f}')
        ax1.set_xlabel("Temperature")
        ax1.set_ylabel("Susceptibility")
        ax1.legend(loc='best')
        ax1.grid(True, alpha=0.3)

        textstr = f'$\\chi^2_\\nu = {reduced_chi2:.3f}$\n(dof = {dof})'
        ax1.text(0.05, 0.95, textstr, transform=ax1.transAxes, fontsize=12,
                 verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        plt.tight_layout()
        plt.savefig(os.path.join(CONFIG["RESULTS_DIR"], f"{output_prefix}.pdf"), bbox_inches='tight')
        plt.close(fig1)

        # 图2：T > Tc 对数图
        if len(T_above) > 2:
            fig2 = plt.figure(figsize=(6, 5))
            ax2 = fig2.add_subplot(111)
            dist_above = T_above - Tc_fit
            dist_above = np.maximum(dist_above, 1e-10)
            ax2.loglog(dist_above, X_above, 'ro', alpha=0.7, label='Data (T > Tc)', markersize=6)

            T_line = np.logspace(np.log10(np.min(dist_above)), np.log10(np.max(dist_above)), 100)
            X_line = A_above * T_line ** (-gamma_fit) + B_above
            ax2.loglog(T_line, X_line, 'r-', linewidth=2, label=f'Fit, γ={gamma_fit:.3f}')

            logT = np.log(dist_above)
            logX = np.log(X_above)
            if len(logT) > 1:
                coeffs = np.polyfit(logT, logX, 1)
                line_fit = np.exp(coeffs[1]) * dist_above ** coeffs[0]
                ax2.loglog(dist_above, line_fit, 'r--', alpha=0.7, label=f'Linear fit slope={-coeffs[0]:.3f}')

            ax2.set_xlabel("T - Tc (log scale)")
            ax2.set_ylabel("χ (log scale)")
            ax2.set_title(f"T > Tc   A={A_above:.3f}±{A_above_err:.3f}")
            ax2.legend(fontsize=9)
            ax2.grid(True, alpha=0.3, which='both')
            plt.tight_layout()
            plt.savefig(os.path.join(CONFIG["RESULTS_DIR"], f"{output_prefix}1.pdf"), bbox_inches='tight')
            plt.close(fig2)

        # 图3：T < Tc 对数图
        if len(T_below) > 2:
            fig3 = plt.figure(figsize=(6, 5))
            ax3 = fig3.add_subplot(111)
            dist_below = Tc_fit - T_below
            dist_below = np.maximum(dist_below, 1e-10)
            ax3.loglog(dist_below, X_below, 'bo', alpha=0.7, label='Data (T < Tc)', markersize=6)

            T_line = np.logspace(np.log10(np.min(dist_below)), np.log10(np.max(dist_below)), 100)
            X_line = A_below * T_line ** (-gamma_fit) + B_below
            ax3.loglog(T_line, X_line, 'b-', linewidth=2, label=f'Fit, γ={gamma_fit:.3f}')

            logT = np.log(dist_below)
            logX = np.log(X_below)
            if len(logT) > 1:
                coeffs = np.polyfit(logT, logX, 1)
                line_fit = np.exp(coeffs[1]) * dist_below ** coeffs[0]
                ax3.loglog(dist_below, line_fit, 'b--', alpha=0.7, label=f'Linear fit slope={-coeffs[0]:.3f}')

            ax3.set_xlabel("Tc - T (log scale)")
            ax3.set_ylabel("χ (log scale)")
            ax3.set_title(f"T < Tc   A={A_below:.3f}±{A_below_err:.3f}")
            ax3.legend(fontsize=9)
            ax3.grid(True, alpha=0.3, which='both')
            plt.tight_layout()
            plt.savefig(os.path.join(CONFIG["RESULTS_DIR"], f"{output_prefix}2.pdf"), bbox_inches='tight')
            plt.close(fig3)

        # 控制台输出
        print("\n=== Critical exponent fitting results ===")
        print(f"Tc = {Tc_fit:.4f} ± {Tc_err:.4f}")
        print(f"γ  = {gamma_fit:.4f} ± {gamma_err:.4f}")
        print(f"R²  = {r2:.4f}")
        print(f"χ²  = {chi2:.4f}")
        print(f"Reduced χ² = {reduced_chi2:.4f} (dof = {dof})")
        print(f"T > Tc: A+ = {A_above:.4f} ± {A_above_err:.4f}, B+ = {B_above:.4f}")
        print(f"T < Tc: A- = {A_below:.4f} ± {A_below_err:.4f}, B- = {B_below:.4f}")

        return {
            'Tc': Tc_fit, 'Tc_err': Tc_err,
            'gamma': gamma_fit, 'gamma_err': gamma_err,
            'A_above': A_above, 'A_above_err': A_above_err,
            'A_below': A_below, 'A_below_err': A_below_err,
            'B_above': B_above, 'B_below': B_below,
            'r2': r2,
            'chi2': chi2, 'reduced_chi2': reduced_chi2, 'dof': dof
        }

    except Exception as e:
        print(f"拟合失败: {e}")
        return False

# ==================== 第四部分：TWO-NN 本征维数计算与分析 ====================
def intrinsic_dimension_two_nn(points, discard_fraction=0, metric='euclidean', n_jobs=-1, return_fit_data=False):
    """使用 TWO-NN 方法计算点集的本征维数"""
    points = np.asarray(points)
    n_samples = points.shape[0]
    if n_samples < 3:
        raise ValueError(f"样本数不足3，当前 {n_samples}")
    nn = NearestNeighbors(n_neighbors=3, metric=metric, n_jobs=n_jobs)
    nn.fit(points)
    dist, _ = nn.kneighbors(points)
    r1 = dist[:,1]
    r2 = dist[:,2]
    eps = 1e-12
    r1 = np.where(r1==0, eps, r1)
    r2 = np.where(r2==0, eps, r2)
    mu = r2 / r1
    mu = mu[np.isfinite(mu)]
    mu = np.maximum(mu, 1.0)
    mu_sorted = np.sort(mu)
    keep = int(len(mu_sorted) * (1 - discard_fraction))
    mu_keep = mu_sorted[:keep]
    N = len(mu_keep)
    j = np.arange(1, N+1)
    F = j / (N+1)
    x = np.log(mu_keep)
    y = -np.log(1 - F)
    slope = np.sum(x*y) / np.sum(x**2)
    y_pred = slope * x
    residuals = y - y_pred
    mse = np.sum(residuals**2) / (len(x)-1)
    std_slope = np.sqrt(mse / np.sum(x**2))
    if return_fit_data:
        return slope, std_slope, x, y
    else:
        return slope

def analyze_intrinsic_dimension(data_path=None):
    """加载生成的文本数据，计算每个温度下的本征维数，并绘制 TWO-NN 拟合图和温度-维数曲线"""
    if data_path is None:
        data_path = CONFIG.get("MAIN_OUTPUT_PATH", None)
        if data_path is None:
            print("MAIN_OUTPUT_PATH")
            return
    if not os.path.exists(data_path):
        print(f"数据文件 {data_path} 不存在，请先运行生成任务")
        return
    with open(data_path, 'r') as f:
        data = json.load(f)
    results = data["results_prompt"]  # 列表，每个元素有 temperature 和 texts
    embedder = Embed()  # 使用默认模型路径
    fit_list = []      # (temp, slope, x, y)
    temps = []
    ids = []
    stds = []
    for item in results:
        temp = item["temperature"]
        texts = item["texts"]
        if len(texts) < 3:
            continue
        vecs = embedder.get_vec(texts)
        try:
            slope, std_slope, x, y = intrinsic_dimension_two_nn(vecs, return_fit_data=True)
        except Exception as e:
            print(f"温度 {temp} 计算失败: {e}")
            continue
        fit_list.append((temp, slope, x, y))
        temps.append(temp)
        ids.append(slope)
        stds.append(std_slope)
        print(f"温度 {temp}: d = {slope:.3f} ± {std_slope:.4f}")
    if not fit_list:
        print("无有效数据")
        return
    # 排序
    fit_list.sort(key=lambda x: x[0])
    sorted_data = sorted(zip(temps, ids, stds), key=lambda x: x[0])
    temps_s, ids_s, stds_s = zip(*sorted_data)
    # 绘制子图
    n = len(fit_list)
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols*4, rows*3))
    if rows==1 and cols==1:
        axes = np.array([axes])
    axes = axes.flatten()
    for idx, (temp, slope, x, y) in enumerate(fit_list):
        ax = axes[idx]
        ax.scatter(x, y, s=5, alpha=0.5, color='blue')
        x_fit = np.linspace(x.min(), x.max(), 50)
        y_fit = slope * x_fit
        ax.plot(x_fit, y_fit, 'r-', lw=1.5)
        ax.set_title(f'T={temp}, d={slope:.2f}', fontsize=10)
        ax.set_xlabel('ln(μ)')
        ax.set_ylabel('-ln(1-F)')
        ax.grid(True, alpha=0.3)
    for idx in range(len(fit_list), len(axes)):
        axes[idx].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(CONFIG["RESULTS_DIR"], "2NN_fit.pdf"), bbox_inches='tight')
    plt.close()
    # 绘制温度-维数曲线
    plt.figure(figsize=(10,6))
    plt.errorbar(temps_s, ids_s, yerr=stds_s, marker='o', linestyle='-', color='b', label='Intrinsic Dimension')
    plt.xlabel('Temperature')
    plt.ylabel('Intrinsic Dimension')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig(os.path.join(CONFIG["RESULTS_DIR"], "Id.pdf"), bbox_inches='tight')
    plt.close()
    # 打印结果
    result_list = [{"temperature": t, "Id": s, "std": st} for t,s,st in zip(temps_s, ids_s, stds_s)]
    print("本征维数结果:", result_list)

def analyze_intrinsic_dimensions(data_path=None, embedder=None, plot=True, model_label=None):
    """
    加载生成的文本数据，计算每个温度下的本征维数，并绘制 TWO-NN 拟合图和温度-维数曲线。

    参数:
        data_path: JSON 文件路径
        embedder: Embed 实例（若为 None 则使用默认 Embed()）
        plot: 是否绘图保存
        model_label: 用于文件命名的模型标签（可选）
    返回:
        (temps_s, ids_s, stds_s) 元组，均为列表；若失败返回 (None, None, None)
    """
    if data_path is None:
        data_path = CONFIG.get("MAIN_OUTPUT_PATH", None)
        if data_path is None:
            print("MAIN_OUTPUT_PATH")
            return None, None, None
    if not os.path.exists(data_path):
        print(f"数据文件 {data_path} 不存在，请先运行生成任务")
        return None, None, None
    with open(data_path, 'r') as f:
        data = json.load(f)
    results = data.get("two_nn_results") or data.get("results_prompt")
    if results is None:
        print("JSON 中缺少 'two_nn_results' 或 'results_prompt' 字段")
        return None, None, None
    if embedder is None:
        embedder = Embed()
    fit_list = []
    temps = []
    ids = []
    stds = []
    for item in results:
        temp = item["temperature"]
        texts = item["texts"]
        if len(texts) < 3:
            continue
        vecs = embedder.get_vec(texts)
        try:
            slope, std_slope, x, y = intrinsic_dimension_two_nn(vecs, return_fit_data=True)
            mask = x <= 5.0
            x, y = x[mask], y[mask]
            slope = np.sum(x * y) / np.sum(x ** 2)
        except Exception as e:
            print(f"温度 {temp} 计算失败: {e}")
            continue
        fit_list.append((temp, slope, x, y))
        temps.append(temp)
        ids.append(slope)
        stds.append(std_slope)
        print(f"温度 {temp}: d = {slope:.3f} ± {std_slope:.4f}")
    if not fit_list:
        print("无有效数据")
        return None, None, None
    fit_list.sort(key=lambda x: x[0])
    sorted_data = sorted(zip(temps, ids, stds), key=lambda x: x[0])
    temps_s, ids_s, stds_s = zip(*sorted_data)

    if plot:
        # ---------- 子图：每个温度的 TWO-NN 拟合详情 ----------
        n = len(fit_list)
        cols = 4
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3))
        if rows == 1 and cols == 1:
            axes = np.array([axes])
        axes = axes.flatten()

        for idx, (temp, slope, x, y) in enumerate(fit_list):
            ax = axes[idx]
            ax.scatter(x, y, s=5, alpha=0.5, color='blue', label='Data')
            x_fit = np.linspace(x.min(), x.max(), 50)
            y_fit = slope * x_fit
            ax.plot(x_fit, y_fit, 'r-', lw=1.5, label=f'Fit: d={slope:.2f}')

            # 计算 R²
            y_pred = slope * x
            ss_res = np.sum((y - y_pred) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            r2 = 1 - ss_res / ss_tot if ss_tot != 0 else 0.0

            ax.set_title(f'T={temp:.3f}, d={slope:.2f}, $R^2$={r2:.3f}', fontsize=10)
            ax.set_xlabel('ln(μ)')
            ax.set_ylabel('-ln(1-F)')
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)

        for idx in range(len(fit_list), len(axes)):
            axes[idx].set_visible(False)

        plt.tight_layout()
        subplot_filename = f"2NN_fit_{model_label}.pdf" if model_label else "2NN_fit.pdf"
        subplot_path = os.path.join(CONFIG["RESULTS_DIR"], subplot_filename)
        plt.savefig(subplot_path, bbox_inches='tight')
        plt.close()
        print(f"TWO-NN 拟合子图已保存至: {subplot_path}")

    return temps_s, ids_s, stds_s