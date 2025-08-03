from setuptools import setup

package_name = 'cone_detection'

setup(
    name=package_name,
    version='1.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='jmish',
    maintainer_email='jimishmodi09@gmail.com',
    description='Cone detection and classification using LiDAR data',
    license='Apache-2.0',
    entry_points={
    'console_scripts': [
        'cone_detector_node = cone_detection.cone_detector_node:main',
        'training_extractor = cone_detection.training_data_extractor:main',
        'train_model = cone_detection.train_classifier:main',
    ],
},
)
