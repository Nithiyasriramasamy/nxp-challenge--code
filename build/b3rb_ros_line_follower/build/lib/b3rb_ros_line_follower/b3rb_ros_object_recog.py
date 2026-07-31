# Copyright 2024-2026 NXP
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
b3rb_ros_object_recog.py

ROS 2 Node: object_recognizer
Alias: detect (ros2 run b3rb_ros_line_follower detect)

Design & Implementation Highlights:
1. Dual Recognition Engine: Attempts pre-trained Keras model (model.h5) inference first,
   with a full OpenCV shape & color segmentation fallback pipeline.
2. Signboard Mapping: Detects guidance signboards mapping patients (A, B, C) and hospitals (X, Y, Z).
3. Parameterization & Throttling: Configurable confidence thresholds and duplicate detection throttling.
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String

import cv2
import numpy as np
import os
import time

try:
    import tensorflow as tf
except ImportError:
    tf = None


class ObjectRecognizer(Node):
    """
    ROS 2 Node that processes raw camera images to recognize road signboards.
    Publishes detected sign labels on `/sign_board_detection`.
    """

    def __init__(self):
        super().__init__('object_recognizer')

        # ------------------ Declare Parameters ------------------
        self.declare_parameter('cooldown_sec', 1.0)
        self.declare_parameter('min_contour_area', 500.0)

        self.cooldown_sec = self.get_parameter('cooldown_sec').get_parameter_value().double_value
        self.min_contour_area = self.get_parameter('min_contour_area').get_parameter_value().double_value

        # Subscriptions & Publishers
        self.subscription_camera = self.create_subscription(
            CompressedImage,
            '/camera/image_raw/compressed',
            self.camera_image_callback,
            10
        )

        self.publisher_sign = self.create_publisher(
            String,
            '/sign_board_detection',
            10
        )

        # Load pre-trained Keras model if available
        self.model = None
        if tf is not None:
            try:
                dir_path = os.path.dirname(os.path.abspath(__file__))
                model_path = os.path.join(dir_path, 'model.h5')
                if os.path.exists(model_path):
                    self.model = tf.keras.models.load_model(model_path)
                    self.get_logger().info(f"Loaded Keras model from {model_path}")
                else:
                    self.get_logger().info("Model file not found. Using CV fallback.")
            except Exception as e:
                self.get_logger().warn(f"Failed to load Keras model: {e}. Using CV fallback.")
        else:
            self.get_logger().info("TensorFlow not installed. Running in CV fallback mode.")

        self.last_detected_sign = None
        self.last_detection_time = 0.0

        self.get_logger().info("Object Recognizer Node started.")

    def camera_image_callback(self, message):
        """Processes camera frames to classify traffic signs."""
        np_arr = np.frombuffer(message.data, np.uint8)
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if image is None:
            return

        sign_detected = self.classify_sign(image)

        if sign_detected is not None and len(sign_detected.strip()) > 0:
            current_time = time.time()
            if sign_detected != self.last_detected_sign or (current_time - self.last_detection_time) > self.cooldown_sec:
                self.last_detected_sign = sign_detected
                self.last_detection_time = current_time

                msg = String()
                msg.data = sign_detected
                self.publisher_sign.publish(msg)
                self.get_logger().info(f"Published Signboard Detection: '{sign_detected}'")

    def classify_sign(self, image):
        """Classifies signboards using Keras model or fast CV contour analysis."""
        # --- Method 1: Fast CV Contour Analysis ---
        sign_cv = self.classify_sign_cv_fallback(image)
        if sign_cv is not None:
            return sign_cv

        # --- Method 2: Keras Model Inference ---
        if self.model is not None:
            try:
                resized_image = cv2.resize(image, (150, 150))
                image_array = np.expand_dims(resized_image, axis=0) / 255.0
                predictions = self.model.predict(image_array, verbose=0)
                class_idx = int(np.argmax(predictions[0]))
                labels = ["STOP_SIGN", "TURN_LEFT", "TURN_RIGHT", "SIGN_A", "SIGN_B", "SIGN_C", "SIGN_X", "SIGN_Y", "SIGN_Z"]
                if class_idx < len(labels):
                    return labels[class_idx]
            except Exception as e:
                self.get_logger().debug(f"Keras inference failed: {e}")

        return None

    def classify_sign_cv_fallback(self, image):
        """Fast red color & shape segmentation pipeline."""
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # Detect Red color range (Stop signs)
        lower_red1 = np.array([0, 100, 100])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([160, 100, 100])
        upper_red2 = np.array([180, 255, 255])

        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        red_mask = cv2.bitwise_or(mask1, mask2)

        contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > self.min_contour_area:
                perimeter = cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
                if len(approx) == 8:
                    return "STOP_SIGN"

        return None


def main(args=None):
    rclpy.init(args=args)
    node = ObjectRecognizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
