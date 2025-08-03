#!/usr/bin/env python3
import csv
import shlex
import subprocess
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud
from sklearn.cluster import DBSCAN
import os
import sys

class TrainingDataExtractor(Node):
    def __init__(self, csv_writer):
        super().__init__('training_data_extractor')
        self.csv_writer = csv_writer
        
        # Parameters (same as detection node)
        self.eps = 0.3
        self.min_samples = 4
        self.max_distance = 30.0
        self.min_height = 0.05
        self.max_height = 1.0
        self.min_intensity = 2.0
        self.n_bins = 32
        
        # Subscribe to pointcloud
        self.subscription = self.create_subscription(
            PointCloud, '/carmaker/pointcloud',
            self.pointcloud_callback, 10)
        
        self.last_stamp = None
        self.get_logger().info('Training data extractor started')
    
    def pointcloud_callback(self, msg):
        """Extract features from each frame"""
        # Avoid duplicate timestamps
        if msg.header.stamp == self.last_stamp:
            return
        self.last_stamp = msg.header.stamp
        
        # Convert to numpy
        if not msg.points:
            return
        
        points = np.array([[p.x, p.y, p.z] for p in msg.points])
        intensities = np.zeros(len(points))
        
        # Extract intensity
        for channel in msg.channels:
            if channel.name.lower() in ('intensity', 'intensities'):
                intensities = np.array(channel.values)
                break
        
        if len(intensities) == 0:
            return
        
        # Filter points
        distances = np.linalg.norm(points[:, :2], axis=1)
        mask = (distances < self.max_distance) & \
               (points[:, 2] > self.min_height) & \
               (points[:, 2] < self.max_height) & \
               (intensities > self.min_intensity)
        
        filtered_points = points[mask]
        filtered_intensities = intensities[mask]
        
        if len(filtered_points) < self.min_samples:
            return
        
        # DBSCAN clustering
        clustering = DBSCAN(eps=self.eps, min_samples=self.min_samples)
        labels = clustering.fit_predict(filtered_points[:, :2])
        
        # Process each cluster
        for label in set(labels):
            if label == -1:
                continue
            
            cluster_points = filtered_points[labels == label]
            cluster_intensities = filtered_intensities[labels == label]
            
            if len(cluster_points) < self.min_samples:
                continue
            
            # Validate cluster (basic cone checks)
            z_range = cluster_points[:, 2].max() - cluster_points[:, 2].min()
            if not (0.1 <= z_range <= 0.6):
                continue
            
            # Extract features
            features = self.extract_features(cluster_points, cluster_intensities)
            if features is None:
                continue
            
            # Get centroid
            centroid = cluster_points.mean(axis=0)
            x_centroid, y_centroid = centroid[0], centroid[1]
            
            # Simple labeling based on y-coordinate (modify based on your track)
            # Assuming: right side (y > 0) = blue (1), left side (y < 0) = yellow (0)
            label_value = 1 if y_centroid > 0 else 0
            
            # Write to CSV
            row = [x_centroid, y_centroid] + features.tolist() + [label_value]
            self.csv_writer.writerow(row)
    
    def extract_features(self, points, intensities):
        """Extract vertical intensity profile features"""
        try:
            z_min, z_max = points[:, 2].min(), points[:, 2].max()
            if z_max - z_min < 0.01:
                return None
            
            # Create vertical bins
            bins = np.linspace(z_min, z_max, self.n_bins + 1)
            profile = []
            
            for i in range(self.n_bins):
                mask = (points[:, 2] >= bins[i]) & (points[:, 2] < bins[i+1])
                if mask.any():
                    profile.append(intensities[mask].mean())
                else:
                    profile.append(0.0)
            
            # Add differences between adjacent bins
            diffs = np.diff(profile)
            features = np.array(profile + diffs.tolist())
            
            return features
        except:
            return None

def main():
    if len(sys.argv) < 2:
        print("Usage: ros2 run cone_detection training_extractor <rosbag_path1> [rosbag_path2] ...")
        return
    
    rosbag_paths = sys.argv[1:]
    output_csv = 'cone_training_data.csv'
    
    rclpy.init()
    
    with open(output_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        
        # Write header
        header = ['x', 'y'] + [f'bin_{i}' for i in range(32)] + \
                [f'diff_{i}' for i in range(31)] + ['label']
        writer.writerow(header)
        
        extractor = TrainingDataExtractor(writer)
        
        # Process each rosbag
        for bag_path in rosbag_paths:
            print(f"Processing {bag_path}...")
            
            # Play rosbag
            cmd = f'ros2 bag play {bag_path} --clock'
            process = subprocess.Popen(shlex.split(cmd))
            
            # Spin while bag is playing
            while process.poll() is None:
                rclpy.spin_once(extractor, timeout_sec=0.1)
            
            process.wait()
            print(f"Finished processing {bag_path}")
        
        extractor.destroy_node()
    
    rclpy.shutdown()
    print(f"Training data saved to {output_csv}")

if __name__ == '__main__':
    main()
