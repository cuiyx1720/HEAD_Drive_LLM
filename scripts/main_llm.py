from envs.llm_scenario_metadrive_env import LLMDriveEnv   # 这里换成你 LLMDriveEnv 文件的路径
from policy.llm_policy.LLM_policy import LLMPolicy
import time
import argparse

def parse_args_cfgs():
    parser = argparse.ArgumentParser(description='LLM Drive Configuration')
    parser.add_argument('--mode', type=str, default='api', choices=['ollama', 'api'])
    parser.add_argument('--model', type=str, default='deepseek-chat',
                        choices=['deepseek-r1:1.5b', 'llama3:latest', 'gemma3:2b',  'phi3:mini', 'gemma3:27b',
                                 'deepseek-chat', 'deepseek-reasoner'])
    parser.add_argument('--start_seed', type=int, default=20
                        ,help="21右拐")
    parser.add_argument('--use_render', type=int, default=False)
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args_cfgs()
    print("🚗 Starting LLM Drive...")
    print(f"🚀 Using <{args.model}> model with <{args.mode}> mode.")
    env = LLMDriveEnv(dict(
        map="X",
        horizon=400,
        log_level=50,
        accident_prob=0.3,
        traffic_density=0.2,
        agent_policy=LLMPolicy,
        llm_mode=args.mode,
        llm_model=args.model,
        use_render=args.use_render,
        start_seed=args.start_seed,
    ))

    obs, info = env.reset()
    start_time = time.time()
    step_times = []
    for step in range(1000):
        step_start = time.time()
        obs, reward, terminated, truncated, info = env.step(None)
        step_end = time.time()
        step_duration = step_end - step_start
        step_times.append(step_duration)
        if terminated or truncated:
            print(f"")
            break
    env.close()
    total_time = time.time() - start_time
    if step_times:
        avg_step_time = sum(step_times) / len(step_times)
        print(f"🔥 Episode terminated at {step + 1} step, Episode finished in {total_time:.2f}s.")
        print(f"⏱️ Average step time: {avg_step_time:.4f}s, Fastest: {min(step_times):.4f}s, Slowest: {max(step_times):.4f}s.")
        env.save_results()