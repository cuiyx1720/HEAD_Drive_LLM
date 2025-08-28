import numpy as np
from metadrive.component.lane.point_lane import PointLane
from metadrive.component.vehicle.PID_controller import PIDController
from metadrive.policy.base_policy import BasePolicy
from metadrive.policy.manual_control_policy import ManualControlPolicy
from metadrive.utils.math import not_zero, wrap_to_pi, norm
from policy.llm_policy.utils.LLM_velocity import llm_expected_speed
import math

class FrontBackObjects:
    def __init__(self, front_ret, back_ret, front_dist, back_dist):
        self.front_objs = front_ret
        self.back_objs = back_ret
        self.front_dist = front_dist
        self.back_dist = back_dist
    @classmethod
    def get_find_front_back_objs(cls, objs, lane, position, max_distance, ref_lanes=None):
        if ref_lanes is not None:
            assert lane in ref_lanes
        idx = lane.index[-1] if ref_lanes is not None else None
        left_lane = ref_lanes[idx - 1] if ref_lanes is not None and idx > 0 else None
        right_lane = ref_lanes[idx + 1] if ref_lanes is not None and idx + 1 < len(ref_lanes) else None
        lanes = [left_lane, lane, right_lane]
        min_front_long = [max_distance if lane is not None else None for lane in lanes]
        min_back_long = [max_distance if lane is not None else None for lane in lanes]
        front_ret = [None, None, None]
        back_ret = [None, None, None]
        find_front_in_current_lane = [False, False, False]
        find_back_in_current_lane = [False, False, False]
        current_long = [lane.local_coordinates(position)[0] if lane is not None else None for lane in lanes]
        left_long = [lane.length - current_long[idx] if lane is not None else None for idx, lane in enumerate(lanes)]
        for i, lane in enumerate(lanes):
            if lane is None:
                continue
            for obj in objs:
                if obj.lane is lane:
                    long = lane.local_coordinates(obj.position)[0] - current_long[i]
                    if min_front_long[i] > long > 0:
                        min_front_long[i] = long
                        front_ret[i] = obj
                        find_front_in_current_lane[i] = True
                    if long < 0 and abs(long) < min_back_long[i]:
                        min_back_long[i] = abs(long)
                        back_ret[i] = obj
                        find_back_in_current_lane[i] = True
                elif not find_front_in_current_lane[i] and lane.is_previous_lane_of(obj.lane):
                    long = obj.lane.local_coordinates(obj.position)[0] + left_long[i]
                    if min_front_long[i] > long > 0:
                        min_front_long[i] = long
                        front_ret[i] = obj
                elif not find_back_in_current_lane[i] and obj.lane.is_previous_lane_of(lane):
                    long = obj.lane.length - obj.lane.local_coordinates(obj.position)[0] + current_long[i]
                    if min_back_long[i] > long:
                        min_back_long[i] = long
                        back_ret[i] = obj
        return cls(front_ret, back_ret, min_front_long, min_back_long)


def calculate_approximate_edge_distance(vehicle1, vehicle2):
    center_distance = np.linalg.norm(vehicle1.position - vehicle2.position)
    subtraction_distance = (vehicle1.LENGTH / 2.0) + (vehicle2.LENGTH / 2.0)
    approx_edge_distance = center_distance - subtraction_distance
    return max(0.0, approx_edge_distance)

def process_data(ego_vehicle, objs, num_others):
    # surrounding_vehicles = list(self.get_surrounding_vehicles(objects))
    objs.sort(
        key=lambda v: norm(ego_vehicle.position[0] - v.position[0], ego_vehicle.position[1] - v.position[1])
    )
    objs += [None] * num_others

    result = {
        "ego_velocity": math.sqrt(ego_vehicle.velocity_km_h[0] ** 2 + ego_vehicle.velocity_km_h[1] ** 2),
        "ego_acc": (np.linalg.norm(ego_vehicle.velocity) - np.linalg.norm(ego_vehicle.last_velocity)) / 0.1,
        "surrounding_vehicles": []
    }
    pos1 = ego_vehicle.position
    head1 = ego_vehicle.heading_theta
    v1 = ego_vehicle.velocity_km_h

    for vehicle in objs[0: num_others]:
        vehicle_data = {}
        if vehicle is not None:
            pos2 = vehicle.position
            v2 = vehicle.velocity_km_h
            relative_position = calculate_approximate_edge_distance(vehicle,ego_vehicle)
            vehicle_data["relative_position"] = relative_position
            # 相对速度
            relative_velocity = ego_vehicle.convert_to_local_coordinates(v2, v1)
            relative_velocity_value = math.sqrt(relative_velocity[0] ** 2 + relative_velocity[1] ** 2)
            vehicle_data["relative_velocity"] = relative_velocity_value
            # 相对方向
            dx = pos2[0] - pos1[0]
            dy = pos2[1] - pos1[1]
            global_angle = math.atan2(dy, dx)
            relative_angle = global_angle - head1
            relative_angle = (relative_angle + math.pi) % (2 * math.pi) - math.pi
            relative_angle_deg = math.degrees(relative_angle)

            if -30.0 < relative_angle_deg <= 30.0:  # -30°~30° 正前方
                direction = "前方"
            elif 30.0 < relative_angle_deg <= 90.0:  # 30°~90° 右前方
                direction = "右前方"
            elif 90.0 < relative_angle_deg <= 150.0:  # 90°~150° 右后侧
                direction = "右后方"
            elif relative_angle_deg > 150.0 or relative_angle_deg <= -150.0:  # 150°~-150° 正后方
                direction = "后方"
            elif -150.0 < relative_angle_deg <= -90.0:  # -150°~-90° 左后侧
                direction = "左后方"
            else:  # -90°~-30° 左前方
                direction = "左前方"
            vehicle_data["relative_direction"] = direction

            # 相对速度方向
            dvx = relative_velocity[0]
            dvy = relative_velocity[1]
            global_vel_angle = math.atan2(dvy, dvx)
            relative_vel_angle = global_vel_angle - head1
            relative_vel_angle = (relative_vel_angle + math.pi) % (2 * math.pi) - math.pi
            relative_vel_angle_deg = math.degrees(relative_vel_angle)

            # todo 加入相对速度方向
            # if abs(relative_vel_angle_deg) <= 45.0:
            #     vel_direction = "front"
            # elif abs(relative_vel_angle_deg) >= 180 - 45.0:
            #     vel_direction = "back"
            # elif -180 + 45.0 < relative_vel_angle_deg < -45.0:
            #     vel_direction = "left"
            # else:
            #     vel_direction = "right"
        else:
            vehicle_data = {
                "relative_position": None,
                "relative_velocity": None,
                "relative_direction": None,}
        result["surrounding_vehicles"].append(vehicle_data)
    return result

class LLMPolicy(BasePolicy):
    DEBUG_MARK_COLOR = (219, 3, 252, 255)
    TAU_ACC = 0.6  # [s]
    TAU_HEADING = 0.3  # [s]
    TAU_LATERAL = 0.8  # [s]
    TAU_PURSUIT = 0.5 * TAU_HEADING  # [s]
    KP_A = 1 / TAU_ACC
    KP_HEADING = 1 / TAU_HEADING
    KP_LATERAL = 1 / TAU_LATERAL  # [1/s]
    MAX_STEERING_ANGLE = np.pi / 3  # [rad]
    DELTA_SPEED = 5  # [m/s]
    DISTANCE_WANTED = 10.0      # Desired jam distance to the front vehicle
    TIME_WANTED = 1.5  # [s]    # Desired time gap to the front vehicle
    DELTA = 10.0  # []          # Exponent of the velocity term
    DELTA_RANGE = [3.5, 4.5]    # Range of delta when chosen randomly
    LANE_CHANGE_FREQ = 50  # [step]
    LANE_CHANGE_SPEED_INCREASE = 10
    SAFE_LANE_CHANGE_DISTANCE = 15
    MAX_LONG_DIST = 30
    MAX_SPEED = 100  # km/h
    NORMAL_SPEED = 30  # km/h
    CREEP_SPEED = 5
    ACC_FACTOR = 1.0
    DEACC_FACTOR = -5
    def __init__(self, control_object, random_seed):
        super(LLMPolicy, self).__init__(control_object=control_object, random_seed=random_seed)
        self.routing_target_lane = None
        self.available_routing_index_range = None
        self.overtake_timer = self.np_random.randint(0, self.LANE_CHANGE_FREQ)
        self.enable_lane_change = self.engine.global_config.get("enable_idm_lane_change", True)
        self.disable_idm_deceleration = self.engine.global_config.get("disable_idm_deceleration", False)
        self.heading_pid = PIDController(1.7, 0.01, 3.5)
        self.lateral_pid = PIDController(0.3, .002, 0.05)
        self.longitudinal_pid = PIDController(8, 0.0, 0.0)   # 纵向PID
        self.prev_decision = None
        self.prev_decision_info = None
        self.zero_speed_counter = 0
        self.last_valid_speed = 0
        self.routing_target_lane = self.control_object.lane
        self.llm_mode = self.engine.global_config.get("llm_mode", "ollama")
        self.llm_model = self.engine.global_config.get("llm_model", "gemma3:27b")
    def act(self, observation, *args, **kwargs):
        success = self.move_to_next_road()
        all_objects = self.control_object.lidar.get_surrounding_objects(self.control_object)
        ego_target_speed, decision_info, state_description = self._get_llm_speed_decision()
        if ego_target_speed == 0:    # 处理连续零速情况
            self.zero_speed_counter += 1
            ego_target_speed = 0 if self.zero_speed_counter >= 2 else self.last_valid_speed
        else:
            self.last_valid_speed = ego_target_speed
            self.zero_speed_counter = 0

        # 更新历史决策
        self.prev_decision = ego_target_speed
        self.prev_decision_info = decision_info

        try:
            if success and self.enable_lane_change:
                acc_front_obj, acc_front_dist, steering_target_lane = self.lane_change_policy(all_objects)
            else:
                surrounding_objects = FrontBackObjects.get_find_front_back_objs(
                    all_objects,
                    self.routing_target_lane,
                    self.control_object.position,
                    max_distance=self.MAX_LONG_DIST)
                steering_target_lane = self.routing_target_lane
        except:
            steering_target_lane = self.routing_target_lane
        steering = self.steering_control(steering_target_lane)
        ego_vehicle = self.control_object
        speed_error = ego_vehicle.speed - ego_target_speed
        throttle = max(-1.0, min(self.longitudinal_pid.get_result(speed_error), 1.0))
        action = [steering, throttle]

        self._update_action_info(action, ego_target_speed, throttle, decision_info, state_description)
        return action

    def _get_llm_speed_decision(self):
        """处理周围环境数据并调用LLM进行速度决策"""
        ego_vehicle = self.control_object
        keys = list(self.engine.get_objects().keys())
        surrounding_objs = [self.engine.get_objects()[key] for key in keys][1:]
        num_others = 5
        data = process_data(ego_vehicle, surrounding_objs, num_others)
        expected_speed, decision_info, state_description = llm_expected_speed(
            prev_decision=self.prev_decision, data=data, mode=self.llm_mode, model=self.llm_model)
        DEFAULT_IDLE_SPEED = 8.111
        if expected_speed == "IDLE":    # 处理LLM无响应情况
            expected_speed = DEFAULT_IDLE_SPEED
        return expected_speed, decision_info, state_description

    def _update_action_info(self, action, target_speed, throttle, decision_info, state_description):
        """更新动作信息字典"""
        self.action_info.update({
            "action": action,
            "expected_speed": target_speed,
            "ego_target_speed": target_speed,
            "real_speed": self.control_object.speed,
            "throttle": throttle,
            "decision_info": decision_info,
            "state_description": state_description,
        })

    def move_to_next_road(self):
        # routing target lane is in current ref lanes
        current_lanes = self.control_object.navigation.current_ref_lanes
        if self.routing_target_lane is None:
            self.routing_target_lane = self.control_object.lane
            return True if self.routing_target_lane in current_lanes else False
        routing_network = self.control_object.navigation.map.road_network
        if self.routing_target_lane not in current_lanes:
            for lane in current_lanes:
                if self.routing_target_lane.is_previous_lane_of(lane) or \
                        routing_network.has_connection(self.routing_target_lane.index, lane.index):
                    # two lanes connect
                    self.routing_target_lane = lane
                    return True
                    # lane change for lane num change
            return False
        elif self.control_object.lane in current_lanes and self.routing_target_lane is not self.control_object.lane:
            # lateral routing lane change
            self.routing_target_lane = self.control_object.lane
            self.overtake_timer = self.np_random.randint(0, int(self.LANE_CHANGE_FREQ / 2))
            return True
        else:
            return True

    def steering_control(self, target_lane) -> float:
        # heading control following a lateral distance control
        ego_vehicle = self.control_object
        long, lat = target_lane.local_coordinates(ego_vehicle.position)
        lane_heading = target_lane.heading_theta_at(long + 1)
        v_heading = ego_vehicle.heading_theta
        steering = self.heading_pid.get_result(-wrap_to_pi(lane_heading - v_heading))
        steering += self.lateral_pid.get_result(-lat)
        return float(steering)

    def reset(self):
        self.heading_pid.reset()
        self.lateral_pid.reset()
        self.longitudinal_pid.reset()
        self.routing_target_lane = None
        self.available_routing_index_range = None
        self.overtake_timer = self.np_random.randint(0, self.LANE_CHANGE_FREQ)
        # llm_relative
        self.prev_decision = None
        self.prev_decision_info = None
        self.zero_speed_counter = 0
        self.last_valid_speed = 0

    def lane_change_policy(self, all_objects):
        current_lanes = self.control_object.navigation.current_ref_lanes
        surrounding_objects = FrontBackObjects.get_find_front_back_objs(
            all_objects, self.routing_target_lane, self.control_object.position, self.MAX_LONG_DIST, current_lanes
        )
        self.available_routing_index_range = [i for i in range(len(current_lanes))]
        next_lanes = self.control_object.navigation.next_ref_lanes
        lane_num_diff = len(current_lanes) - len(next_lanes) if next_lanes is not None else 0
        if lane_num_diff > 0:
            if current_lanes[0].is_previous_lane_of(next_lanes[0]):
                index_range = [i for i in range(len(next_lanes))]
            else:
                index_range = [i for i in range(lane_num_diff, len(current_lanes))]
            self.available_routing_index_range = index_range
            if self.routing_target_lane.index[-1] not in index_range:
                if self.routing_target_lane.index[-1] > index_range[-1]:
                    if surrounding_objects.left_back_min_distance(
                    ) < self.SAFE_LANE_CHANGE_DISTANCE or surrounding_objects.left_front_min_distance() < 5:
                        self.target_speed = self.CREEP_SPEED
                        return surrounding_objects.front_object(), surrounding_objects.front_min_distance(
                        ), self.routing_target_lane
                    else:
                        self.target_speed = self.NORMAL_SPEED
                        return surrounding_objects.left_front_object(), surrounding_objects.left_front_min_distance(), \
                            current_lanes[self.routing_target_lane.index[-1] - 1]
                else:
                    if surrounding_objects.right_back_min_distance(
                    ) < self.SAFE_LANE_CHANGE_DISTANCE or surrounding_objects.right_front_min_distance() < 5:
                        self.target_speed = self.CREEP_SPEED
                        return surrounding_objects.front_object(), surrounding_objects.front_min_distance(
                        ), self.routing_target_lane,
                    else:
                        self.target_speed = self.NORMAL_SPEED
                        return surrounding_objects.right_front_object(), surrounding_objects.right_front_min_distance(), \
                            current_lanes[self.routing_target_lane.index[-1] + 1]
        if abs(self.control_object.speed_km_h - self.NORMAL_SPEED) > 3 and surrounding_objects.has_front_object(
        ) and abs(surrounding_objects.front_object().speed_km_h -
                  self.NORMAL_SPEED) > 3 and self.overtake_timer > self.LANE_CHANGE_FREQ:
            right_front_speed = surrounding_objects.right_front_object().speed_km_h if surrounding_objects.has_right_front_object() else self.MAX_SPEED \
                if surrounding_objects.right_lane_exist() and surrounding_objects.right_front_min_distance() > self.SAFE_LANE_CHANGE_DISTANCE and surrounding_objects.right_back_min_distance() > self.SAFE_LANE_CHANGE_DISTANCE else None
            front_speed = surrounding_objects.front_object().speed_km_h if surrounding_objects.has_front_object(
            ) else self.MAX_SPEED
            left_front_speed = surrounding_objects.left_front_object().speed_km_h if surrounding_objects.has_left_front_object() else self.MAX_SPEED \
                if surrounding_objects.left_lane_exist() and surrounding_objects.left_front_min_distance() > self.SAFE_LANE_CHANGE_DISTANCE and surrounding_objects.left_back_min_distance() > self.SAFE_LANE_CHANGE_DISTANCE else None
            if left_front_speed is not None and left_front_speed - front_speed > self.LANE_CHANGE_SPEED_INCREASE:
                expect_lane_idx = current_lanes.index(self.routing_target_lane) - 1
                if expect_lane_idx in self.available_routing_index_range:
                    return surrounding_objects.left_front_object(), surrounding_objects.left_front_min_distance(), \
                        current_lanes[expect_lane_idx]
            if right_front_speed is not None and right_front_speed - front_speed > self.LANE_CHANGE_SPEED_INCREASE:
                expect_lane_idx = current_lanes.index(self.routing_target_lane) + 1
                if expect_lane_idx in self.available_routing_index_range:
                    return surrounding_objects.right_front_object(), surrounding_objects.right_front_min_distance(), \
                        current_lanes[expect_lane_idx]
        self.target_speed = self.NORMAL_SPEED
        self.overtake_timer += 1
        return surrounding_objects.front_object(), surrounding_objects.front_min_distance(), self.routing_target_lane