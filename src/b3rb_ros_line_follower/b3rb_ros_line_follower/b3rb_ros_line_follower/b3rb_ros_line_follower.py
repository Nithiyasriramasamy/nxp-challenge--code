# Copyright 2024-2026 NXP
# Copyright 2016 Open Source Robotics Foundation, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
b3rb_ros_line_follower.py

ROS 2 Node: line_follower
Alias: runner (ros2 run b3rb_ros_line_follower runner)

Tuned Competition Controller with Clean Signboard Handling:
1. Clean Signboard Detection: Logs detected signboards without corrupting PID steering with artificial bias offsets.
2. Sector-Directional LIDAR Obstacle Avoidance: Left obstacle forces AVOID_RIGHT steer (-0.45),
   Right obstacle forces AVOID_LEFT steer (+0.45).
3. Chassis Self-Reflection Filtering: Ignores LIDAR ranges < 0.15m to prevent false bumper hard braking at startup.
4. Startup Drive Velocity Guarantee: Immediately commands 0.30 m/s drive velocity on launch in START_AND_NAVIGATE.
5. REP-103 Closed-Loop Steering Law: pd_raw = P_out + I_out + D_out.
6. 20 Hz Control Rate (0.05s timer): Low-latency control loop.
"""

import rclpy
from rclpy.node import Node
import time
import math
from sensor_msgs.msg import Joy, LaserScan
from std_msgs.msg import String
from synapse_msgs.msg import EdgeVectors, ServerCommunication

QOS_PROFILE_DEFAULT = 10
PI = math.pi

# ------------------ Tuned Constants ------------------
KP_STEER_DEFAULT = 0.0052
KI_STEER_DEFAULT = 0.0001
KD_STEER_DEFAULT = 0.0016
INTEGRAL_WINDUP_LIMIT = 20.0

SPEED_STRAIGHT_DEFAULT = 0.30
SPEED_CURVE_DEFAULT = 0.20
SPEED_SHARP_DEFAULT = 0.12
SPEED_SEARCH_DEFAULT = 0.08

LINE_LOST_SEARCH_TIMEOUT = 0.5
LINE_LOST_STOP_TIMEOUT = 2.5

# Clamped Steering Limits (±0.45)
TURN_LIMIT_MIN = -0.45
TURN_LIMIT_MAX = 0.45


class MissionState:
    START_AND_NAVIGATE = "START_AND_NAVIGATE"
    SEARCHING_PATIENT = "SEARCHING_PATIENT"
    PATIENT_PICKUP = "PATIENT_PICKUP"
    NAVIGATING_TO_HOSPITAL = "NAVIGATING_TO_HOSPITAL"
    HOSPITAL_VERIFICATION_AND_DROP = "HOSPITAL_VERIFICATION_AND_DROP"
    PARKING = "PARKING"
    MISSION_COMPLETE = "MISSION_COMPLETE"


class LineTrackingState:
    TRACKING = "TRACKING"
    SEARCHING = "SEARCHING"
    SAFE_STOP = "SAFE_STOP"


class AvoidanceState:
    LANE_TRACKING = "LANE_TRACKING"
    AVOID_LEFT = "AVOID_LEFT"
    AVOID_RIGHT = "AVOID_RIGHT"
    RETURN_TO_LANE = "RETURN_TO_LANE"


class LineFollower(Node):
    """
    Line Follower Controller with clean signboard integration, LIDAR obstacle avoidance,
    startup drive guarantee, chassis reflection filter, and REP-103 steering law.
    """

    def __init__(self):
        super().__init__('line_follower')

        # ------------------ Declare Parameters ------------------
        self.declare_parameter('kp_steer', KP_STEER_DEFAULT)
        self.declare_parameter('ki_steer', KI_STEER_DEFAULT)
        self.declare_parameter('kd_steer', KD_STEER_DEFAULT)
        self.declare_parameter('speed_straight', SPEED_STRAIGHT_DEFAULT)
        self.declare_parameter('speed_sharp', SPEED_SHARP_DEFAULT)
        self.declare_parameter('buggy_id', 1)
        self.declare_parameter('server_id', 2)

        # Retrieve Parameter Values
        self.kp_steer = self.get_parameter('kp_steer').get_parameter_value().double_value
        self.ki_steer = self.get_parameter('ki_steer').get_parameter_value().double_value
        self.kd_steer = self.get_parameter('kd_steer').get_parameter_value().double_value
        self.speed_straight = self.get_parameter('speed_straight').get_parameter_value().double_value
        self.speed_sharp = self.get_parameter('speed_sharp').get_parameter_value().double_value
        self.buggy_id = self.get_parameter('buggy_id').get_parameter_value().integer_value
        self.server_id = self.get_parameter('server_id').get_parameter_value().integer_value

        # Subscriptions & Publishers
        self.subscription_vectors = self.create_subscription(
            EdgeVectors, '/edge_vectors', self.edge_vectors_callback, QOS_PROFILE_DEFAULT
        )
        self.subscription_lidar = self.create_subscription(
            LaserScan, '/scan', self.lidar_callback, QOS_PROFILE_DEFAULT
        )
        self.subscription_server = self.create_subscription(
            ServerCommunication, '/ServerCommunication', self.server_communication_callback, QOS_PROFILE_DEFAULT
        )
        self.subscription_qr = self.create_subscription(
            String, '/qr_detection', self.qr_detection_callback, QOS_PROFILE_DEFAULT
        )
        self.subscription_signs = self.create_subscription(
            String, '/sign_board_detection', self.sign_board_callback, QOS_PROFILE_DEFAULT
        )

        self.publisher_joy = self.create_publisher(Joy, '/cerebri/in/joy', QOS_PROFILE_DEFAULT)
        self.publisher_server = self.create_publisher(ServerCommunication, '/ServerCommunication', QOS_PROFILE_DEFAULT)

        # PID State Variables
        self.error_integral = 0.0
        self.prev_error = 0.0
        self.prev_derivative = 0.0
        self.last_pid_time = time.time()

        # Steering & Speed Output Variables
        self.target_speed = SPEED_STRAIGHT_DEFAULT
        self.target_turn = 0.0
        self.last_valid_turn = 0.0
        self.pd_steer_output = 0.0

        # State Machines
        self.mission_state = MissionState.START_AND_NAVIGATE
        self.tracking_state = LineTrackingState.TRACKING
        self.avoidance_state = AvoidanceState.LANE_TRACKING
        self.detour_dir = 0.0

        # Timers & Variables
        self.last_vector_time = time.time()
        self.rejoin_start_time = 0.0

        # 5-Sector LIDAR Distances
        self.min_front = float('inf')
        self.min_front_left = float('inf')
        self.min_front_right = float('inf')
        self.min_left = float('inf')
        self.min_right = float('inf')

        # Server Protocol State
        self.rolling_uid = 1
        self.pending_ack_uid = None

        # 20 Hz Control Timer (0.05s period)
        self.control_timer = self.create_timer(0.05, self.control_loop)

        self.get_logger().info("Line Follower initialized (Clean Signboard Line Tracking Active).")

    # ------------------ 20 Hz Control Loop ------------------

    def control_loop(self):
        """
        20 Hz Control Loop: Executes sector-directional LIDAR obstacle avoidance,
        multi-tier gradual braking, lost-line recovery, and PID steering output.
        """
        current_time = time.time()

        # 1. Lost-Line Recovery State Machine
        time_since_vector = current_time - self.last_vector_time

        if time_since_vector > LINE_LOST_STOP_TIMEOUT:
            if self.tracking_state != LineTrackingState.SAFE_STOP:
                self.tracking_state = LineTrackingState.SAFE_STOP
                self.get_logger().warn("SAFE STOP: Line lost for > 2.5s! Stopping vehicle.")
            self.target_speed = 0.0
            self.target_turn = 0.0

        elif time_since_vector > LINE_LOST_SEARCH_TIMEOUT:
            if self.tracking_state != LineTrackingState.SEARCHING:
                self.tracking_state = LineTrackingState.SEARCHING
                self.get_logger().info("LINE LOST: Holding last steering angle and searching slowly...")
            self.target_speed = SPEED_SEARCH_DEFAULT
            self.target_turn = self.last_valid_turn * 0.5

        else:
            self.tracking_state = LineTrackingState.TRACKING

            # Multi-Tier Gradual Braking System
            if self.min_front < 0.35:
                self.target_speed = 0.0  # Emergency Hard Stop
                self.get_logger().warn("HARD BRAKE: Front LIDAR obstacle < 0.35m!", throttle_duration_sec=1.0)
            elif self.min_front < 0.55:
                self.target_speed = 0.10  # Slow approach speed
            elif self.min_front < 0.80:
                self.target_speed = 0.18  # Early caution speed
            else:
                # Normal Lane Speeds
                turn_severity = abs(self.target_turn)
                if turn_severity < 0.12:
                    self.target_speed = self.speed_straight  # 0.30 m/s
                elif turn_severity < 0.30:
                    self.target_speed = SPEED_CURVE_DEFAULT   # 0.20 m/s
                else:
                    self.target_speed = self.speed_sharp   # 0.12 m/s

        # 2. Sector-Directional Obstacle Avoidance Calculation
        raw_steer = self.pd_steer_output

        if self.avoidance_state == AvoidanceState.LANE_TRACKING:
            if self.min_front_left < 0.60 or (self.min_front < 0.80 and self.min_front_left < self.min_front_right):
                self.avoidance_state = AvoidanceState.AVOID_RIGHT
                self.detour_dir = -0.45
                self.get_logger().info(f"LEFT OBSTACLE DETECTED ({self.min_front_left:.2f}m). Steering AVOID_RIGHT.")
            elif self.min_front_right < 0.60 or (self.min_front < 0.80 and self.min_front_right <= self.min_front_left):
                self.avoidance_state = AvoidanceState.AVOID_LEFT
                self.detour_dir = 0.45
                self.get_logger().info(f"RIGHT OBSTACLE DETECTED ({self.min_front_right:.2f}m). Steering AVOID_LEFT.")

        elif self.avoidance_state in [AvoidanceState.AVOID_LEFT, AvoidanceState.AVOID_RIGHT]:
            if self.min_front >= 0.80 and self.min_front_left >= 0.60 and self.min_front_right >= 0.60:
                self.avoidance_state = AvoidanceState.RETURN_TO_LANE
                self.rejoin_start_time = current_time
                self.get_logger().info("Obstacle cleared. Entering RETURN_TO_LANE phase.")

        # Apply State Avoidance Steer
        if self.avoidance_state == AvoidanceState.AVOID_LEFT:
            raw_steer = self.pd_steer_output + 0.45
        elif self.avoidance_state == AvoidanceState.AVOID_RIGHT:
            raw_steer = self.pd_steer_output - 0.45
        elif self.avoidance_state == AvoidanceState.RETURN_TO_LANE:
            elapsed = current_time - self.rejoin_start_time
            if elapsed < 1.5:
                blend_ratio = 1.0 - (elapsed / 1.5)
                return_steer = -self.detour_dir
                raw_steer = self.pd_steer_output + (return_steer * blend_ratio)
            else:
                self.avoidance_state = AvoidanceState.LANE_TRACKING

        # 3. Emergency Mission Safety Check (Pickup/Drop action)
        if self.mission_state in [MissionState.PATIENT_PICKUP, MissionState.HOSPITAL_VERIFICATION_AND_DROP]:
            self.target_speed = 0.0

        # 4. Clamping & Output Assignment
        if self.tracking_state == LineTrackingState.TRACKING:
            self.target_turn = self.clamp_number(raw_steer, TURN_LIMIT_MIN, TURN_LIMIT_MAX)

        self.target_speed = self.clamp_number(self.target_speed, 0.0, self.speed_straight)
        self.target_turn = self.clamp_number(self.target_turn, TURN_LIMIT_MIN, TURN_LIMIT_MAX)

        # Publish Drive Command
        self.publish_drive_commands()

    def clamp_number(self, val, min_val, max_val):
        """Clamps numerical values and protects against NaN/Inf."""
        if math.isnan(val) or math.isinf(val):
            return 0.0
        return float(max(min(val, max_val), min_val))

    def publish_drive_commands(self):
        """Publishes Joy drive commands to /cerebri/in/joy with diagnostic logging."""
        msg = Joy()
        msg.buttons = [1, 0, 0, 0, 0, 0, 0, 1]  # Manual override mode bitmask
        msg.axes = [0.0, float(self.target_speed), 0.0, float(self.target_turn)]
        self.publisher_joy.publish(msg)

        # 1 Hz Drive Command Diagnostic Log
        self.get_logger().info(
            f"DRIVE -> Speed: {self.target_speed:.2f} m/s | Turn: {self.target_turn:.2f} | Avoid: {self.avoidance_state}",
            throttle_duration_sec=1.0
        )

    # ------------------ Callback Implementations ------------------

    def edge_vectors_callback(self, message):
        """
        Receives lane boundaries from edge_vectors_publisher and calculates PID steering.
        """
        current_time = time.time()
        dt = current_time - self.last_pid_time
        self.last_pid_time = current_time

        if dt <= 0.0:
            dt = 0.05

        image_width = float(message.image_width) if message.image_width > 0 else 320.0
        center_x = image_width / 2.0
        vectors_found = message.vector_count

        if vectors_found > 0:
            self.last_vector_time = current_time

            if vectors_found == 2:
                v1_mid_x = (message.vector_1[0].x + message.vector_1[1].x) / 2.0
                v2_mid_x = (message.vector_2[0].x + message.vector_2[1].x) / 2.0
                target_x = (v1_mid_x + v2_mid_x) / 2.0
            else:
                v1_mid_x = (message.vector_1[0].x + message.vector_1[1].x) / 2.0
                target_x = v1_mid_x + (image_width * 0.25) if v1_mid_x < center_x else v1_mid_x - (image_width * 0.25)

            # Error Calculation e(t)
            error = center_x - target_x

            # Proportional Term
            P_out = self.kp_steer * error

            # Integral Term with Anti-Windup
            self.error_integral += error * dt
            self.error_integral = self.clamp_number(self.error_integral, -INTEGRAL_WINDUP_LIMIT, INTEGRAL_WINDUP_LIMIT)
            I_out = self.ki_steer * self.error_integral

            # Derivative Term with Low-Pass Filtering
            raw_derivative = (error - self.prev_error) / dt
            self.prev_error = error
            filtered_derivative = (0.7 * raw_derivative) + (0.3 * self.prev_derivative)
            self.prev_derivative = filtered_derivative
            D_out = self.kd_steer * filtered_derivative

            # Standard REP-103 Control Law
            pd_raw = P_out + I_out + D_out
            self.pd_steer_output = self.clamp_number(pd_raw, TURN_LIMIT_MIN, TURN_LIMIT_MAX)
            self.last_valid_turn = self.pd_steer_output

    def lidar_callback(self, message):
        """
        Calculates 5 LIDAR sectors, filtering out chassis self-reflections (< 0.15m).
        """
        ranges = message.ranges
        if not ranges:
            return

        num_readings = len(ranges)
        front_center = num_readings // 2
        
        # 20 degrees front cone, 60 degrees side cones
        front_width = int(num_readings * 20 / 360)
        side_width = int(num_readings * 60 / 360)

        front_idx_start = max(0, front_center - front_width)
        front_idx_end = min(num_readings, front_center + front_width)
        
        fl_idx_start = max(0, front_center + front_width)
        fl_idx_end = min(num_readings, front_center + front_width + side_width)
        
        fr_idx_start = max(0, front_center - front_width - side_width)
        fr_idx_end = min(num_readings, front_center - front_width)

        f_sec = [r for r in ranges[front_idx_start:front_idx_end] if not math.isnan(r) and not math.isinf(r) and r > 0.15]
        fl_sec = [r for r in ranges[fl_idx_start:fl_idx_end] if not math.isnan(r) and not math.isinf(r) and r > 0.15]
        fr_sec = [r for r in ranges[fr_idx_start:fr_idx_end] if not math.isnan(r) and not math.isinf(r) and r > 0.15]

        self.min_front = min(f_sec) if f_sec else float('inf')
        self.min_front_left = min(fl_sec) if fl_sec else float('inf')
        self.min_front_right = min(fr_sec) if fr_sec else float('inf')

    def qr_detection_callback(self, message):
        """Handles scanned QR codes with Fake Hospital filtering."""
        qr_text = message.data.strip()
        self.get_logger().info(f"QR Scanned: '{qr_text}' [Mission State: {self.mission_state}]")

        if "FAKE_HOSPITAL" in qr_text:
            self.get_logger().warn(f"REJECTED DECOY: Ignored fake hospital QR '{qr_text}'.")
            return

        if self.mission_state in [MissionState.START_AND_NAVIGATE, MissionState.SEARCHING_PATIENT]:
            if "PATIENT" in qr_text:
                self.mission_state = MissionState.PATIENT_PICKUP
                self.get_logger().info(f"PATIENT LOCATED: '{qr_text}'. Stopping for pickup...")
                self.target_speed = 0.0
                self.send_server_update(qr_text)

        elif self.mission_state == MissionState.NAVIGATING_TO_HOSPITAL:
            if "HOSPITAL" in qr_text:
                self.mission_state = MissionState.HOSPITAL_VERIFICATION_AND_DROP
                self.get_logger().info(f"ARRIVED AT ASSIGNED HOSPITAL: '{qr_text}'. Executing drop-off...")
                self.target_speed = 0.0
                self.send_server_update(qr_text)

    def sign_board_callback(self, message):
        """Logs sign board detection without overriding line-following PID steering."""
        sign_text = message.data.strip()
        self.get_logger().info(f"Sign Board Detected: '{sign_text}'")
        if sign_text == "STOP_SIGN":
            self.target_speed = 0.0

    def server_communication_callback(self, message):
        """Handles incoming server messages and ACKs."""
        if message.dest != self.buggy_id:
            return

        payload = message.msg.strip()
        ack = message.ack

        if ack == 1 and message.uid == self.pending_ack_uid:
            self.pending_ack_uid = None

        if payload and payload not in ["OK", "INVALID"]:
            if "HOSPITAL" in payload or payload in ["X", "Y", "Z"]:
                self.mission_state = MissionState.NAVIGATING_TO_HOSPITAL
                self.send_server_ack(message.uid)
            elif "PATIENT" in payload:
                self.mission_state = MissionState.SEARCHING_PATIENT
                self.send_server_ack(message.uid)

        elif payload == "OK" and self.mission_state == MissionState.PARKING:
            self.mission_state = MissionState.MISSION_COMPLETE
            self.target_speed = 0.0

    def send_server_update(self, text_msg):
        """Sends status payload to server."""
        self.rolling_uid = (self.rolling_uid + 1) % 256
        self.pending_ack_uid = self.rolling_uid

        server_msg = ServerCommunication()
        server_msg.src = self.buggy_id
        server_msg.dest = self.server_id
        server_msg.uid = self.rolling_uid
        server_msg.ack = 0
        server_msg.msg = text_msg

        self.publisher_server.publish(server_msg)

    def send_server_ack(self, received_uid):
        """Sends ACK packet back to server."""
        ack_msg = ServerCommunication()
        ack_msg.src = self.buggy_id
        ack_msg.dest = self.server_id
        ack_msg.uid = received_uid
        ack_msg.ack = 1
        ack_msg.msg = ""

        self.publisher_server.publish(ack_msg)


def main(args=None):
    rclpy.init(args=args)
    node = LineFollower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
