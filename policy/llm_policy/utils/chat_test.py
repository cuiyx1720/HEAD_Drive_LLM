from langchain_community.llms import Ollama

llm = Ollama(
    base_url='http://127.0.0.1:11434',
    model="gemma3:27b",  # deepseek-r1:1.5b  llama3.2   deepseek-r1:1.5b-nothink   phi3:mini  gemma:2b  gemma2 qwen3:0.6b gemma3:27b
    temperature=0.1,
    top_p=0.9,
)

# 流式调用
for chunk in llm.stream("请用中文回答: 自动驾驶是什么?"):
    print(chunk, end='', flush=True)  # 实时打印