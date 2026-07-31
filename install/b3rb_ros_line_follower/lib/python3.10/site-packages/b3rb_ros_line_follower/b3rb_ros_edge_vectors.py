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

Smooth Continuous Line Tracking Architecture:
1. 45% ROI Crop (crop_height_pct = 0.45): Looks 108 pixels ahead so the buggy anticipates curves smoothly.
2. Black Tape Thresholding (threshold_black = 65): Reliably captures black tape lines under shadows and lighting.
3. 12-Frame Grace Memory: Maintains smooth vector trajectory through brief visual dropouts.
4. Exponential Moving Average Center Smoothing (alpha=0.35): Prevents sudden steering jumps on sharp bends.
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from synapse_msgs.msg import EdgeVectors

import numpy as np
import cv2
import math
import time

QOS_PROFILE_DEFAULT = 10
PI = math.pi

COLOR_RED = (0, 0, 255)
COLOR_BLUE = (255, 0, 0)
COLOR_GREEN = (0, 255, 0)
COLOR_YELLOW = (0, 255, 255)

VECTOR_MAGNITUDE_MINIMUM = 2.25
THRESHOLD_BLACK = 65


class EdgeVectorsPublisher(Node):
    """
    Competition-Grade Vision Node with 45% ROI Crop, threshold_black = 65,
    and 12-frame grace memory for smooth continuous track tracking.
    """

    def __init__(self):
        super().__init__('edge_vectors_publisher')

        # ------------------ Declare Parameters ------------------
        self.declare_parameter('crop_height_pct', 0.45)
        self.declare_parameter('publish_debug_images', True)
        self.declare_parameter('default_track_width_px', 160.0)
        self.declare_parameter('max_grace_frames', 12)

        self.crop_height_pct = self.get_parameter('crop_height_pct').get_parameter_value().double_value
        self.publish_debug = self.get_parameter('publish_debug_images').get_parameter_value().bool_value
        self.default_track_width = self.get_parameter('default_track_width_px').get_parameter_value().double_value
        self.max_grace_frames = self.get_parameter('max_grace_frames').get_parameter_value().integer_value

        # Historical Memory & Temporal Tracking
        self.track_width_memory = self.default_track_width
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

        self.get_logger().info("Edge Vectors Publisher (45% Lookahead ROI Active).")

    def publish_debug_image(self, publisher, image):
        """Helper function to publish OpenCV debug images to ROS topics."""
        if not self.publish_debug or publisher is None or image is None:
            return
        message = CompressedImage()
        _, encoded_data = cv2.imencode('.jpg', image)
        message.format = "jpeg"
        message.data = encoded_data.tobytes()
        publisher.publish(message)

    def extract_contour_vector(self, contour, lower_h, upper_h):
        """Extracts top and bottom endpoints (vector) from a track boundary contour."""
        coordinates = contour[:, 0, :]
        min_y = np.min(coordinates[:, 1])
        max_y = np.max(coordinates[:, 1])

        min_y_coords = coordinates[coordinates[:, 1] == min_y]
        max_y_coords = coordinates[coordinates[:, 1] == max_y]

        p1 = [float(min_y_coords[0][0]), float(min_y_coords[0][1] + upper_h)]
        p2 = [float(max_y_coords[0][0]), float(max_y_coords[0][1] + upper_h)]
        return [p1, p2]

    def process_image_for_edge_vectors(self, image):
        """
        Crops 45% ROI (108px lookahead), thresholds black tape lines (intensity <= 65),
        extracts left and right edge vectors, and applies 12-frame grace memory.
        """
        img_h, img_w, _ = image.shape
        lower_h = int(img_h * self.crop_height_pct)
        upper_h = int(img_h - lower_h)
        img_center_x = img_w / 2.0

        # 1. Crop 45% ROI
        roi = image[upper_h:]
        dynamic_min_area = (img_w * lower_h) * 0.0003

        # 2. Convert to Grayscale & Gaussian Blur
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # 3. Binary Thresholding for Black Tape Lines (threshold_black = 65)
        thresh = cv2.threshold(blurred, THRESHOLD_BLACK, 255, cv2.THRESH_BINARY_INV)[1]

        # 4. Morphological Close followed by Open
        kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        thresh_closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel_close)
        thresh_clean = cv2.morphologyEx(thresh_closed, cv2.MORPH_OPEN, kernel_open)

        # 5. Extract Contours (RETR_EXTERNAL)
        raw_contours, _ = cv2.findContours(thresh_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        valid_contours = []
        for c in raw_contours:
            area = cv2.contourArea(c)
            if area >= dynamic_min_area:
                x, y, w, h = cv2.boundingRect(c)
                if w >= 4 and h >= 10:
                    valid_contours.append(c)

        debug_overlay = roi.copy()
        cv2.line(debug_overlay, (int(img_center_x), 0), (int(img_center_x), lower_h), COLOR_YELLOW, 1)

        vectors = []

        if valid_contours:
            reference_x = self.prev_lane_center_x if self.prev_lane_center_x is not None else img_center_x

            left_contours = []
            right_contours = []

            for c in valid_contours:
                M = cv2.moments(c)
                if M["m00"] > 0:
                    cx = M["m10"] / M["m00"]
                    if cx < reference_x:
                        left_contours.append((c, cx))
                    else:
                        right_contours.append((c, cx))

            # Pick largest contour by area on each side
            left_c = max(left_contours, key=lambda item: cv2.contourArea(item[0]))[0] if left_contours else None
            right_c = max(right_contours, key=lambda item: cv2.contourArea(item[0]))[0] if right_contours else None

            if left_c is not None and right_c is not None:
                v_left = self.extract_contour_vector(left_c, lower_h, upper_h)
                v_right = self.extract_contour_vector(right_c, lower_h, upper_h)
                vectors.append(v_left)
                vectors.append(v_right)

                raw_center_x = ((v_left[0][0] + v_left[1][0]) / 2.0 + (v_right[0][0] + v_right[1][0]) / 2.0) / 2.0

                # EMA Center Smoothing (alpha = 0.35)
                alpha = 0.35
                if self.prev_lane_center_x is None:
                    self.prev_lane_center_x = raw_center_x
                else:
                    self.prev_lane_center_x = (alpha * raw_center_x) + ((1.0 - alpha) * self.prev_lane_center_x)

                measured_w = (v_right[0][0] + v_right[1][0]) / 2.0 - (v_left[0][0] + v_left[1][0]) / 2.0
                if 120.0 < measured_w < 220.0:
                    self.track_width_memory = 0.85 * self.track_width_memory + 0.15 * measured_w

                if self.publish_debug:
                    cv2.drawContours(debug_overlay, [left_c, right_c], -1, COLOR_GREEN, 2)

            elif left_c is not None:
                v_left = self.extract_contour_vector(left_c, lower_h, upper_h)
                v_right = [
                    [v_left[0][0] + self.track_width_memory, v_left[0][1]],
                    [v_left[1][0] + self.track_width_memory, v_left[1][1]]
                ]
                vectors.append(v_left)
                vectors.append(v_right)

                raw_center_x = (v_left[0][0] + v_left[1][0]) / 2.0 + (self.track_width_memory / 2.0)
                alpha = 0.35
                if self.prev_lane_center_x is None:
                    self.prev_lane_center_x = raw_center_x
                else:
                    self.prev_lane_center_x = (alpha * raw_center_x) + ((1.0 - alpha) * self.prev_lane_center_x)

                if self.publish_debug:
                    cv2.drawContours(debug_overlay, [left_c], -1, COLOR_BLUE, 2)

            elif right_c is not None:
                v_right = self.extract_contour_vector(right_c, lower_h, upper_h)
                v_left = [
                    [v_right[0][0] - self.track_width_memory, v_right[0][1]],
                    [v_right[1][0] - self.track_width_memory, v_right[1][1]]
                ]
                vectors.append(v_left)
                vectors.append(v_right)

                raw_center_x = (v_right[0][0] + v_right[1][0]) / 2.0 - (self.track_width_memory / 2.0)
                alpha = 0.35
                if self.prev_lane_center_x is None:
                    self.prev_lane_center_x = raw_center_x
                else:
                    self.prev_lane_center_x = (alpha * raw_center_x) + ((1.0 - alpha) * self.prev_lane_center_x)

                if self.publish_debug:
                    cv2.drawContours(debug_overlay, [right_c], -1, COLOR_BLUE, 2)

            self.grace_frames_remaining = self.max_grace_frames
            self.last_valid_vectors = vectors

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
            f"Raw Contours: {len(raw_contours)} | Valid: {len(valid_contours)} | Center: {center_str} | Grace: {self.grace_frames_remaining}",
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

        vectors = self.process_image_for_edge_vectors(image)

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
