OLLAMA_URL = "http://localhost:11434"

# The two models already on my PC. Add a stock model here to compare it too,
# for example "qwen3.5:4b" if I pull it later.
DEFAULT_MODELS = [
    "huihui_ai/qwen3-abliterated:4b-instruct-2507-q4_K_M",
    "qwen3-6b-heretic:latest",
]

TEMPERATURE = 0.1
NUM_PREDICT = 300
TIMEOUT_SECONDS = 180
