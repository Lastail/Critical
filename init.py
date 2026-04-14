# init.py
import os

# ==================== 全局 API 端点列表 ====================
GLOBAL_API_ENDPOINTS = [
    "http://10.128.3.38:8103/v1", 
    "http://10.128.3.38:8102/v1", 
    "http://10.128.3.38:8104/v1",
    "http://10.128.3.38:8105/v1",
    "http://10.128.3.38:8106/v1",
]

# 当前使用的端点索引
CURRENT_ENDPOINT_INDEX = 0

# ==================== 与端点一一对应的模型路径列表（供本地加载，如 Embed 类） ====================
API_MODEL_PATHS = [
    "./Qwen/Qwen3-32B",
    "./Qwen/Qwen3-1.7B",
    "./Qwen/Qwen3-4B", 
    "./Qwen/Qwen3-8B",
    "./Qwen/Qwen3-14B",
]

# ==================== 与端点一一对应的模型名称（供 API 请求，服务器要求完整路径） ====================
API_MODEL_NAMES = [
    "/models/Qwen/Qwen3-32B",
    "/models/Qwen/Qwen3-1.7B",
    "/models/Qwen/Qwen3-4B",
    "/models/Qwen/Qwen3-8B",
    "/models/Qwen/Qwen3-14B",
]

# ==================== 统一配置字典 ====================
CONFIG = {
    # ---------- 硬件与环境 ----------
    "CUDA_VISIBLE_DEVICES": "0",           # 用于嵌入模型（如果还有）
    "TOKENIZERS_PARALLELISM": "false",
    "DEVICE": "cuda:0",
    "RESULTS_DIR": "./results",            # 所有结果存放目录

    # ---------- 大模型 API 配置（生成文本用） ----------
    "API_KEY": "EMPTY",
    "MAX_TOKENS": 330,
    "TOKENS":300,
    "MAX_ATTEMPTS": 10000000,
    "NUM_SAMPLES_PER_TEMP": 1000,
    "MAX_WORKERS": 1000,
    "THINKING_ENABLED": False,

    # ---------- 原始温度列表 ----------
    # "ORIGINAL_TEMPERATURES": [
    #     0.6, 0.8, 1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.35, 1.4, 1.45, 1.5,
    #     1.55, 1.6, 1.65, 1.7, 1.75, 1.8, 1.85, 1.9, 1.95, 2.0, 2.2, 2.4, 2.6, 2.8,
    #     3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0
    # ],
    "ORIGINAL_TEMPERATURES": [
        0.6, 0.8, 1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.35, 1.4, 1.45, 1.5,
        1.55, 1.6, 1.65, 1.7, 1.75, 1.8, 1.85, 1.9, 1.95, 2.0, 2.4, 2.6, 2.8,
        3.0, 4.0, 5.0, 6.0, 8.0, 10.0
    ],

    # ---------- 采样参数 ----------
    "NUM_SAMPLES": 1000,
    "PROMPTS_FILE": "/public/home/ruanhj/Semantic/sampling/wikipedia_prompts.json",

    # ---------- 输出文件名 ----------
    "MAIN_OUTPUT_FILE": "origin.json",
}

# ==================== 直接内嵌的 prompts 列表（替代原来的 EMBED_MODEL_PATH） ====================
PROMPTS = [
    {
        "id": "wiki",
        "text": "Title: Rehderella\nExcerpt: Rehderella is an unusual and monotypic barnacle genus restricted to Easter Island and Pitcairn Island. Rehderella belyaevi is its only species.  Two other barnacle species are found in the intertidal zone of these islands. Euraphia devaneyi is much larger, and possesses calcareous basis. Tesseropora sp. has four shell plates with a single row of pores in shell wall. Both Euraphia and Rehderella have six shell wall plates. Rehderella differs from both in its membraneous basis and fusion of opercular plates o\n\nPlease continue writing the article from where you left off, without repeating any of the previous content:"
    },
    {
        "id": "wiki_Chinese",
        "text": "Rehderella 是一种罕见且独特的藤壶属，仅分布于复活节岛和皮特凯恩岛。Rehderella belyaevi 是其唯一物种。 在这两个岛屿的潮间带还发现了另外两种藤壶。Euraphia devaneyi 体型大得多，并具有钙质基底。Tesseropora sp. 拥有四块壳板，壳壁上有一排孔。Euraphia 和 Rehderella 均有六块壳壁板。Rehderella 与这两者的区别在于其膜质基底以及盖板的融合。\nPlease continue writing the article from where you left off, as long as possible, without repeating any of the previous content:"
    },
    {
        "id": "poem",
        "text": "If I could save time in a bottle\nthe first thing that I'd like to do\nis to save every day until eternity passes away\njust to spend them with you\nIf I could save time in a bottle\nthe first thing that I'd like to do\nis to save every day until eternity passes away\njust to spend them with you\nIf I could make days last forever\nif words could make wishes come true\nI'd save every day like a treasure and then\nagain I would spend them with you\nPlease continue writing the article from where you left off, as long as possible, without repeating any of the previous content:"
    },
    {
        "id": "joke",
        "text": "Tommy: How is your little brother, Johnny? Johnny: He is ill in bed. He hurt himself.\nTommy: That's too bad. How did that happen?\nJohnny: We played who could lean furthest out of the window, and he won.\nPlease continue writing the article from where you left off, as long as possible, without repeating any of the previous content:"
    },
    {
        "id": "novel",
        "text": "At the period when these events took place, I had just returned from a scientific research in the disagreeable territory of Nebraska, in the United States. In virtue of my office as Assistant Professor in the Museum of Natural History in Paris, the French Government had attached me to that expedition. After six months in Nebraska, I arrived in New York towards the end of March, laden with a precious collection. My departure for France was fixed for the first days in May. Meanwhile I was occupying myself in classifying my mineralogical, botanical, and zoological riches, when the accident happened to the Scotia.\nPlease continue writing the article from where you left off, as long as possible, without repeating any of the previous content:"
    },
    {
        "id": "nosence",
        "text": "我认为，鲁智深在三打白骨精时就不应该骑共享单车，因为强扭的瓜，很容易会产生契可尼效应，非常不利于红酒的发酵。因此说你在假车库用1级头盔去测试烟雾弹的射速，无异于是在拿克莱因瓶去测量母猪产后的良民证。所以说西施的手法究竟高不高明、容颜究竟是不是沉鱼落雁。他俩究竟有没有在珠穆朗玛峰上划过船，谁见过？总而总之，言而言之，不想当将军的理发师，演唱会开得再好，你能比得过会下棋爱跳舞的画家吗？所以你就很孤独。\nPlease continue writing the article from where you left off, as long as possible, without repeating any of the previous content:"
    }
]

# 设置环境变量
os.environ["CUDA_VISIBLE_DEVICES"] = CONFIG["CUDA_VISIBLE_DEVICES"]
os.environ["TOKENIZERS_PARALLELISM"] = CONFIG["TOKENIZERS_PARALLELISM"]

# 创建必要的文件夹
os.makedirs(CONFIG["RESULTS_DIR"], exist_ok=True)
# 注意：原来的 EMBED_MODEL_PATH 已删除，所以不再创建那个目录

# 补全输出文件路径
CONFIG["MAIN_OUTPUT_PATH"] = os.path.join(CONFIG["RESULTS_DIR"], CONFIG["MAIN_OUTPUT_FILE"])
# CONFIG["TWO_NN_DATA_PATH"] = os.path.join(CONFIG["RESULTS_DIR"], CONFIG["TWO_NN_DATA_FILE"])