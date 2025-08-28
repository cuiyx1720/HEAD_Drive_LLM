from langchain_ollama import OllamaLLM
from langchain_openai import ChatOpenAI
import re, os

def llm_expected_speed(prev_decision=None, data=None, mode="ollama", model="gemma3:27b"):
    prompt = build_prompt(data)
    wrapper = LLMWrapper(mode=mode , model=model)
    llm_response = wrapper.query_llm(prompt)
    expected_speed = parse_speeed(llm_response)
    if expected_speed is None:
        expected_speed = "IDLE"
    print(f"[LLM 期望速度为] {expected_speed} m/s")
    return expected_speed, llm_response, prompt

class LLMWrapper:
    def __init__(self, mode: str = "ollama", model: str = "gemma3:27b"):
        self.mode = mode
        self.model = model
        if mode == "ollama":
            self.llm = OllamaLLM(
                base_url="http://127.0.0.1:11434",
                model=model,
                temperature=0.2,
                top_p=0.9 )
        elif mode == "api":
            os.environ["OPENAI_API_KEY"] = 'sk-bd22adb9e5fd45ccb83049229ae9a0e7'
            self.llm = ChatOpenAI(
                temperature=0.1,
                model_name=model,
                max_tokens=1000,
                request_timeout=60,
                openai_api_base="https://api.deepseek.com",
                timeout=60 )
        else:
            raise ValueError("⚠ Mode must be ollama or api")

    def query_llm(self, prompt: str) -> str:
        response_text = ""
        for chunk in self.llm.stream(input=prompt):
            if hasattr(chunk, "content"):
                response_text += chunk.content
            else:
                response_text += str(chunk)
        print(response_text)
        return response_text

def build_prompt(data):
    state_description = (
        f"6. 以下是自车的状态信息:\n"
        f"   - 当前速度: {data['ego_velocity'] / 3.6 :.2f} m/s\n"
    )
    if data["surrounding_vehicles"]:
        state_description += "7. 周围车辆信息:\n"
        for i, vehicle in enumerate(data["surrounding_vehicles"]):
            if vehicle["relative_direction"] is not None:
                state_description += (
                    f"   - Vehicle {i}: 方向={vehicle['relative_direction']}, "
                    f"距离={vehicle['relative_position']:.2f} m\n")
    else:
        state_description += "7. 周围没有车辆\n"

    prompt = f"""
    1. 你是宇宙中最为经验丰富、反应迅速的驾驶员，具备扎实的驾驶常识与良好的风险意识。你的任务是根据当前自车状态及周围车辆的动态信息，合理选择期望行驶速度。
    2. 过于保守而导致的极低车速是不被允许的。当环境风险较低时，应及时提速至合理水平，通常建议为 8 m/s，以确保通行效率。
    3. 在存在较高风险时，必须显著降低车速，以保障安全，期望速度应低于3m/s
    4. 输出格式为：Speed:<值>，其中 <值> 为期望速度，单位为 m/s，必须给出一个明确的数值，且取值范围限定在 0 到 9 之间。
    5. 请按照以下结构化格式填写决策理由，不得更改格式，仅填写空格部分：
        Reason: 最近车辆为 Vehicle ____，位于 ____（方向），相对距离为 ____ 米，判断为 [高风险 / 中等风险 / 无明显风险]。根据整体环境评估，决定设定期望速度为 ____ m/s，理由为 ____。
    {state_description}
    """
    return prompt

def parse_speeed(response_text: str): # 解析 LLM 输出，提取期望速度
    match = re.search(r"Speed:\s*([0-9]*\.?[0-9]+)", response_text)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            return None
    return None