from metadrive.envs.metadrive_env import MetaDriveEnv
from renderer.head_renderer import HeadTopDownRenderer
from typing import Union, Dict, AnyStr, Optional, Tuple, Callable
from metadrive.utils import clip, Config
import numpy as np
import cv2
import os
import pandas as pd, mediapy
from datetime import datetime

class LLMDriveEnv(MetaDriveEnv):
    @classmethod
    def default_config(cls):
        config = super(LLMDriveEnv, cls).default_config()
        config.update(dict(
            llm_mode=None,
            llm_model=None,))
        return config
    def __init__(self, config: Optional[Union[Dict, Config]] = None):
        super(LLMDriveEnv, self).__init__(config)
        self.head_renderer = None
        self.frames = []
        self.decision_info_list = []
        self.step_counter = 0
        self.llm_mode = config.get("llm_mode", "ollama")
        self.llm_model = config.get("llm_model", "gemma3:27b")
        save_dir = "../artifacts"
        os.makedirs(save_dir, exist_ok=True)
        self.folder_name = os.path.join(save_dir, f"{self.llm_model}_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}")
        os.makedirs(self.folder_name, exist_ok=True)

    def step(self, actions: Union[Union[np.ndarray, list], Dict[AnyStr, Union[list, np.ndarray]], int]):
        obs, reward, terminated, truncated, info = super().step(actions)
        step_id = self.step_counter
        self.step_counter += 1

        decision_info = info.get("decision_info")
        state_description = info.get("state_description")
        expected_speed = info.get("expected_speed")
        real_speed = info.get("real_speed")
        throttle = info.get("throttle")
        ego_target_speed = info.get("ego_target_speed")

        frame = self.render(
            mode="topdown",
            window=True,
            screen_record=True,
            screen_size=(800, 800),
            text={
                "step": step_id,
                "expected_speed": expected_speed,
                "ego_target_speed": ego_target_speed,
                "real_speed": real_speed,
                "throttle": throttle,
                "error": (expected_speed - real_speed) if expected_speed is not None and real_speed is not None else None,
            },
        )
        self.frames.append(frame)
        cv2.imwrite(os.path.join(self.folder_name, f"step_{step_id}.png"),
                    cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

        self.decision_info_list.append({
            "step": step_id,
            "decision_info": decision_info,
            "state_description": state_description,
            "expected_speed": expected_speed,
            "real_speed": real_speed,
        })

        return obs, reward, terminated, truncated, info

    def reset(self, *args, **kwargs):
        result = super().reset(*args, **kwargs)
        obs, info = result, {}
        self.head_renderer = HeadTopDownRenderer(self)
        if self.head_renderer:
            self.head_renderer.reset()
        self.frames = []
        self.decision_info_list = []
        self.step_counter = 0
        return obs, info
    def save_results(self):
        excel_path = os.path.join(self.folder_name, "decision_info.xlsx")
        video_path = os.path.join(self.folder_name, "llm.mp4")
        df = pd.DataFrame(self.decision_info_list)
        df.to_excel(excel_path, index=False)
        mediapy.write_video(video_path, self.frames, fps=60)
        print(f"🎯 Results saved to {self.folder_name}")
        if os.path.exists(excel_path):
            print(f"✅ Excel file saved: {excel_path}")
        if os.path.exists(video_path):
            print(f"✅ Video file saved: {video_path}")