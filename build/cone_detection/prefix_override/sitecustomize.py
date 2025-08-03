import sys
if sys.prefix == '/usr':
    sys.real_prefix = sys.prefix
    sys.prefix = sys.exec_prefix = '/home/jimish/ros2_ws/src/cone_detection/install/cone_detection'
