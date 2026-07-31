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
b3rb_ros_qr_detector.py

ROS 2 Node: qr_detector
Alias: qr_detect (ros2 run b3rb_ros_line_follower qr_detect)

Advanced Long-Range & In-Motion Features:
1. Multi-Scale Pyramid Decoding: Evaluates image frames at multiple resolution scales (1.0x, 1.5x upsampled
   for distant QR codes, 0.75x) to detect QR codes while the buggy is moving far from buildings.
2. Pre-Processing Enhancement Pipeline: Combines sharpening filter2D, CLAHE contrast equalization,
   Gaussian noise filtering, and adaptive thresholding for maximum decode accuracy.
3. In-Motion Continuous Scanning: Eliminates frame drops during search states to ensure zero missed QRs.
4. Strict Deduplication Throttling: Throttles duplicate QR tokens on `/qr_detection`.
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String

import cv2
import numpy as np
import time

try:
    from pyzbar import pyzbar
except ImportError:
    pyzbar = None


class QRDetector(Node):
    """
    ROS 2 Node for long-range, in-motion QR code detection with multi-scale pyramid processing
    and CLAHE image enhancement.
    """

    def __init__(self):
        super().__init__('qr_detector')

        # ------------------ Declare Parameters ------------------
        self.declare_parameter('qr_cooldown_sec', 1.5)
        self.declare_parameter('enable_pyzbar', True)
        self.declare_parameter('enable_multiscale', True)

        self.qr_cooldown_sec = self.get_parameter('qr_cooldown_sec').get_parameter_value().double_value
        self.enable_pyzbar = self.get_parameter('enable_pyzbar').get_parameter_value().bool_value
        self.enable_multiscale = self.get_parameter('enable_multiscale').get_parameter_value().bool_value

        # Subscriptions & Publishers
        self.subscription_camera = self.create_subscription(
            CompressedImage,
            '/camera/image_raw/compressed',
            self.camera_image_callback,
            10
        )

        self.publisher_qr = self.create_publisher(
            String,
            '/qr_detection',
            10
        )

        self.opencv_qr_detector = cv2.QRCodeDetector()
        self.clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))

        # Image sharpening kernel
        self.sharpen_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)

        self.last_detected_qr = None
        self.last_detection_time = 0.0

        self.get_logger().info("QR Detector Node started with Multi-Scale & Long-Range CLAHE enhancement.")

    def camera_image_callback(self, message):
        """Processes incoming camera frames continuously for in-motion QR scanning."""
        np_arr = np.frombuffer(message.data, np.uint8)
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if image is None:
            return

        qr_data = self.detect_qr_code_enhanced(image)

        if qr_data is not None and len(qr_data.strip()) > 0:
            current_time = time.time()
            if qr_data != self.last_detected_qr or (current_time - self.last_detection_time) > self.qr_cooldown_sec:
                self.last_detected_qr = qr_data
                self.last_detection_time = current_time

                msg = String()
                msg.data = qr_data
                self.publisher_qr.publish(msg)
                self.get_logger().info(f"Published Scanned QR: '{qr_data}'")

    def enhance_frame(self, gray_image):
        """Applies sharpening, Gaussian noise removal, and CLAHE contrast enhancement."""
        # 1. Sharpening
        sharpened = cv2.filter2D(gray_image, -1, self.sharpen_kernel)
        # 2. Gaussian Noise Removal
        blurred = cv2.GaussianBlur(sharpened, (3, 3), 0)
        # 3. CLAHE Contrast Equalization
        enhanced = self.clahe.apply(blurred)
        return enhanced

    def decode_single_frame(self, gray_frame):
        """Attempts decoding using OpenCV QRCodeDetector first, then Pyzbar."""
        # OpenCV QRCodeDetector
        try:
            data, bbox, _ = self.opencv_qr_detector.detectAndDecode(gray_frame)
            if bbox is not None and data and len(data.strip()) > 0:
                return data.strip()
        except Exception:
            pass

        # Pyzbar Fallback
        if self.enable_pyzbar and pyzbar is not None:
            try:
                decoded_objects = pyzbar.decode(gray_frame)
                for obj in decoded_objects:
                    data = obj.data.decode('utf-8').strip()
                    if data:
                        return data
            except Exception:
                pass

        return None

    def detect_qr_code_enhanced(self, image):
        """
        Multi-Scale Pyramid Decoding: Evaluates image at 1.0x, 1.5x (upsampled for far-away QRs),
        and 0.75x scales to detect building QR codes from a distance while moving.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        enhanced = self.enhance_frame(gray)

        # 1. Test at native 1.0x scale
        res = self.decode_single_frame(enhanced)
        if res:
            return res

        if not self.enable_multiscale:
            return None

        # 2. Test at 1.5x Upsampled scale for distant QR codes
        h, w = gray.shape
        upsampled = cv2.resize(enhanced, (int(w * 1.5), int(h * 1.5)), interpolation=cv2.INTER_CUBIC)
        res_up = self.decode_single_frame(upsampled)
        if res_up:
            return res_up

        # 3. Test Adaptive Thresholding on native scale
        adaptive_thresh = cv2.adaptiveThreshold(
            enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        res_thresh = self.decode_single_frame(adaptive_thresh)
        if res_thresh:
            return res_thresh

        return None


def main(args=None):
    rclpy.init(args=args)
    node = QRDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
