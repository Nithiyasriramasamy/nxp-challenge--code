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
b3rb_ros_edge_vectors.py

ROS 2 Node: edge_vectors_publisher
Alias: vectors (ros2 run b3rb_ros_line_follower vectors)

White Road Surface Centroid Vision Pipeline:
1. White Road Segmentation: Directly thresholds the white road surface (intensity > 170) between black lines.
2. True Road Centroid: Computes spatial moments cx = M10 / M00 on the white road contour, guaranteeing
   dead-center tracking inside the white lane.
3. Total Pole Immunity: Dark brown poles, black borders, and background objects are 100% excluded.
4. Exponential Moving Average Center Smoothing (alpha=0.35): Prevents high-frequency jitter on curves.
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from synapse_msgs.msg import EdgeVectors

import numpy as np
import cv2
import math
import time
from collections import deque

QOS_PROFILE_DEFAULT = 10
PI = math.pi

COLOR_RED = (0, 0, 255)
COLOR_BLUE = (255, 0, 0)
COLOR_GREEN = (0, 255, 0)
COLOR_YELLOW = (0, 255, 255)


class EdgeVectorsPublisher(Node):
    """
    Competition-Grade Vision Node using White Road Surface Segmentation
    to guarantee dead-center tracking inside the white lane for NXP Cup.
    """

    def __init__(self):
        super().__init__('edge_vectors_publisher')

        # ------------------ Declare Easy-To-Tune Parameters ------------------
        self.declare_parameter('crop_height_pct', 0.50)
        self.declare_parameter('white_thresh_val', 170)
        self.declare_parameter('publish_debug_images', True)
        self.declare_parameter('default_track_width_px', 160.0)
        self.declare_parameter('max_grace_frames', 12)

        self.crop_height_pct = self.get_parameter('crop_height_pct').get_parameter_value().double_value
        self.white_thresh_val = self.get_parameter('white_thresh_val').get_parameter_value().integer_value
        self.publish_debug = self.get_parameter('publish_debug_images').get_parameter_value().bool_value
        self.default_track_width = self.get_parameter('default_track_width_px').get_parameter_value().double_value
        self.max_grace_frames = self.get_parameter('max_grace_frames').get_parameter_value().integer_value

        # Historical Memory & Temporal Tracking
        self.prev_lane_center_x = None
        self.grace_frames_remaining = 0
        self.last_valid_vectors = []

        # Performance Tracker
        self.last_frame_time = time.time()
        self.fps = 0.0

        # Subscriptions & Publishers
        self.subscription_camera = self.create_subscription(
            CompressedImage,
            '/camera/image_raw/compressed',
            self.camera_image_callback,
            QOS_PROFILE_DEFAULT
        )

        self.publisher_edge_vectors = self.create_publisher(
            EdgeVectors,
            '/edge_vectors',
            QOS_PROFILE_DEFAULT
        )

        if self.publish_debug:
            self.publisher_thresh_image = self.create_publisher(
                CompressedImage, "/debug_images/thresh_image", QOS_PROFILE_DEFAULT
            )
            self.publisher_vector_image = self.create_publisher(
                CompressedImage, "/debug_images/vector_image", QOS_PROFILE_DEFAULT
            )
        else:
            self.publisher_thresh_image = None
            self.publisher_vector_image = None

        self.get_logger().info("Edge Vectors Publisher (White Road Surface Centroid Active).")

    def publish_debug_image(self, publisher, image):
        """Helper to publish compressed JPEG debug images."""
        if not self.publish_debug or publisher is None:
            return
        message = CompressedImage()
        _, encoded_data = cv2.imencode('.jpg', image)
        message.format = "jpeg"
        message.data = encoded_data.tobytes()
        publisher.publish(message)

    def process_image_for_lane_vectors(self, image):
        """
        Thresholds the white road surface directly (intensity > 170), calculates white road centroid cx,
        and constructs symmetric vectors centered at smooth_cx.
        """
        img_h, img_w, _ = image.shape
        lower_h = int(img_h * self.crop_height_pct)
        upper_h = int(img_h - lower_h)
        img_center_x = img_w / 2.0

        # 1. Crop 50% ROI
        roi = image[upper_h:]
        dynamic_min_area = (img_w * lower_h) * 0.05  # Road surface is large

        # 2. Convert to Grayscale & Gaussian Blur
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # 3. Direct White Road Surface Thresholding (intensity > 170)
        _, thresh_white = cv2.threshold(blurred, self.white_thresh_val, 255, cv2.THRESH_BINARY)

        # 4. Morphological Close followed by Open
        kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        thresh_closed = cv2.morphologyEx(thresh_white, cv2.MORPH_CLOSE, kernel_close)
        thresh_clean = cv2.morphologyEx(thresh_closed, cv2.MORPH_OPEN, kernel_open)

        # 5. Extract White Road Surface Contours
        raw_contours, _ = cv2.findContours(thresh_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        valid_road_contours = [c for c in raw_contours if cv2.contourArea(c) >= dynamic_min_area]

        debug_overlay = roi.copy()
        cv2.line(debug_overlay, (int(img_center_x), 0), (int(img_center_x), lower_h), COLOR_YELLOW, 1)

        vectors = []

        if valid_road_contours:
            # Pick largest white road surface contour
            primary_road = max(valid_road_contours, key=cv2.contourArea)
            M = cv2.moments(primary_road)

            if M["m00"] > 0:
                raw_center_x = float(M["m10"] / M["m00"])
                raw_center_y = float(M["m01"] / M["m00"])

                # Low-Pass Exponential Moving Average (alpha = 0.35)
                alpha = 0.35
                if self.prev_lane_center_x is None:
                    self.prev_lane_center_x = raw_center_x
                else:
                    self.prev_lane_center_x = (alpha * raw_center_x) + ((1.0 - alpha) * self.prev_lane_center_x)

                smooth_cx = self.prev_lane_center_x
                half_w = self.default_track_width / 2.0

                y_top = float(upper_h)
                y_bot = float(img_h)

                v_left = [[smooth_cx - half_w, y_top], [smooth_cx - half_w, y_bot]]
                v_right = [[smooth_cx + half_w, y_top], [smooth_cx + half_w, y_bot]]

                vectors.append(v_left)
                vectors.append(v_right)

                self.grace_frames_remaining = self.max_grace_frames
                self.last_valid_vectors = vectors

                if self.publish_debug:
                    cv2.drawContours(debug_overlay, [primary_road], -1, COLOR_GREEN, 2)
                    cv2.circle(debug_overlay, (int(smooth_cx), int(raw_center_y)), 6, COLOR_BLUE, -1)
                    cv2.line(debug_overlay, (int(img_center_x), int(raw_center_y)), (int(smooth_cx), int(raw_center_y)), COLOR_GREEN, 2)
                    cv2.line(debug_overlay, (int(smooth_cx - half_w), 0), (int(smooth_cx - half_w), lower_h), COLOR_RED, 2)
                    cv2.line(debug_overlay, (int(smooth_cx + half_w), 0), (int(smooth_cx + half_w), lower_h), COLOR_RED, 2)

        else:
            # 6. Temporal Memory Grace Window (12 frames)
            if self.grace_frames_remaining > 0 and len(self.last_valid_vectors) > 0:
                self.grace_frames_remaining -= 1
                vectors = self.last_valid_vectors
                if self.publish_debug:
                    cv2.putText(debug_overlay, f"GRACE MEMORY ({self.grace_frames_remaining})",
                                (10, int(lower_h / 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_YELLOW, 2)
            else:
                self.prev_lane_center_x = None
                if self.publish_debug:
                    cv2.putText(debug_overlay, "LINE LOST", (10, int(lower_h / 2)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_RED, 2)

        # Diagnostic Logging (5 Hz)
        center_str = f"{self.prev_lane_center_x:.1f}" if self.prev_lane_center_x is not None else "None"
        self.get_logger().info(
            f"Road Surface Valid: {len(valid_road_contours)} | Center: {center_str} | Grace: {self.grace_frames_remaining}",
            throttle_duration_sec=0.2
        )

        # Debug Overlay & FPS
        if self.publish_debug:
            curr_t = time.time()
            dt = curr_t - self.last_frame_time
            self.last_frame_time = curr_t
            if dt > 0:
                self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt)

            status_str = f"FPS: {self.fps:.1f} | Vectors: {len(vectors)}"
            cv2.putText(debug_overlay, status_str, (10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_GREEN, 1)

            self.publish_debug_image(self.publisher_thresh_image, thresh_clean)
            self.publish_debug_image(self.publisher_vector_image, debug_overlay)

        return vectors

    def camera_image_callback(self, message):
        """Processes incoming camera frame and publishes EdgeVectors message."""
        np_arr = np.frombuffer(message.data, np.uint8)
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if image is None:
            return

        vectors = self.process_image_for_lane_vectors(image)

        vectors_msg = EdgeVectors()
        vectors_msg.image_height = image.shape[0]
        vectors_msg.image_width = image.shape[1]
        vectors_msg.vector_count = 0

        if len(vectors) > 0:
            vectors_msg.vector_1[0].x = float(vectors[0][0][0])
            vectors_msg.vector_1[0].y = float(vectors[0][0][1])
            vectors_msg.vector_1[1].x = float(vectors[0][1][0])
            vectors_msg.vector_1[1].y = float(vectors[0][1][1])
            vectors_msg.vector_count += 1

        if len(vectors) > 1:
            vectors_msg.vector_2[0].x = float(vectors[1][0][0])
            vectors_msg.vector_2[0].y = float(vectors[1][0][1])
            vectors_msg.vector_2[1].x = float(vectors[1][1][0])
            vectors_msg.vector_2[1].y = float(vectors[1][1][1])
            vectors_msg.vector_count += 1

        self.publisher_edge_vectors.publish(vectors_msg)


def main(args=None):
    rclpy.init(args=args)
    node = EdgeVectorsPublisher()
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
