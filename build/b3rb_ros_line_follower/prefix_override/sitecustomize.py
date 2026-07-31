import sys
if sys.prefix == '/usr':
    sys.real_prefix = sys.prefix
    sys.prefix = sys.exec_prefix = '/home/nithya/Downloads/new ros setup/NXP_CUP_INDIA_2026/install/b3rb_ros_line_follower'
