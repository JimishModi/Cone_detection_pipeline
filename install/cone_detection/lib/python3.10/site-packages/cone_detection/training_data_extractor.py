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

class TrainingDataExtractorDebug(Node):
    def __init__(self, csv_writer):
        super().__init__('training_data_extractor_debug')
        self.csv_writer = csv_writer
        
        # More relaxed parameters for debugging
        self.eps = 0.5  # Increased from 0.3
        self.min_samples = 3  # Decreased from 4
        self.max_distance = 50.0  # Increased from 30.0
        self.min_height = 0.01  # Decreased from 0.05
        self.max_height = 2.0  # Increased from 1.0
        self.min_intensity = 0.5  # Decreased from 2.0
        self.n_bins = 32
        
        # Subscribe to pointcloud
        self.subscription = self.create_subscription(
            PointCloud, '/carmaker/pointcloud',
            self.pointcloud_callback, 10)
        
        self.last_stamp = None
        self.frame_count = 0
        self.total_points = 0
        self.total_clusters = 0
        self.valid_clusters = 0
        
        self.get_logger().info('Debug training data extractor started')
    
    def pointcloud_callback(self, msg):
        """Extract features from each frame with debug info"""
        # Avoid duplicate timestamps
        if msg.header.stamp == self.last_stamp:
            return
        self.last_stamp = msg.header.stamp
        self.frame_count += 1
        
        # Convert to numpy
        if not msg.points:
            self.get_logger().warn(f"Frame {self.frame_count}: No points in message")
            return
        
        points = np.array([[p.x, p.y, p.z] for p in msg.points])
        self.total_points += len(points)
        
        intensities = np.zeros(len(points))
        
        # Extract intensity
        intensity_found = False
        for channel in msg.channels:
            if channel.name.lower() in ('intensity', 'intensities'):
                intensities = np.array(channel.values)
                intensity_found = True
                break
        
        if not intensity_found:
            self.get_logger().warn(f"Frame {self.frame_count}: No intensity channel found")
            return
        
        # Filter points with debug info
        distances = np.linalg.norm(points[:, :2], axis=1)
        height_mask = (points[:, 2] > self.min_height) & (points[:, 2] < self.max_height)
        distance_mask = distances < self.max_distance
        intensity_mask = intensities > self.min_intensity
        
        combined_mask = height_mask & distance_mask & intensity_mask
        
        filtered_points = points[combined_mask]
        filtered_intensities = intensities[combined_mask]
        
        self.get_logger().info(f"Frame {self.frame_count}: {len(points)} -> {len(filtered_points)} points after filtering")
        
        if len(filtered_points) < self.min_samples:
            self.get_logger().warn(f"Frame {self.frame_count}: Too few points after filtering")
            return
        
        # DBSCAN clustering
        clustering = DBSCAN(eps=self.eps, min_samples=self.min_samples)
        labels = clustering.fit_predict(filtered_points[:, :2])
        
        unique_labels = set(labels)
        n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
        self.total_clusters += n_clusters
        
        self.get_logger().info(f"Frame {self.frame_count}: Found {n_clusters} clusters")
        
        # Process each cluster
        for label in unique_labels:
            if label == -1:
                continue
            
            cluster_points = filtered_points[labels == label]
            cluster_intensities = filtered_intensities[labels == label]
            
            self.get_logger().info(f"Cluster {label}: {len(cluster_points)} points")
            
            if len(cluster_points) < self.min_samples:
                continue
            
            # More relaxed validation
            z_range = cluster_points[:, 2].max() - cluster_points[:, 2].min()
            if z_range < 0.05:  # Very relaxed height check
                self.get_logger().info(f"Cluster {label}: Too flat (z_range={z_range:.3f})")
                continue
            
            # Extract features
            features = self.extract_features(cluster_points, cluster_intensities)
            if features is None:
                self.get_logger().info(f"Cluster {label}: Feature extraction failed")
                continue
            
            # Get centroid
            centroid = cluster_points.mean(axis=0)
            x_centroid, y_centroid = centroid[0], centroid[1]
            
            # Simple labeling based on y-coordinate
            label_value = 1 if y_centroid > 0 else 0
            
            # Write to CSV
            row = [x_centroid, y_centroid] + features.tolist() + [label_value]
            self.csv_writer.writerow(row)
            self.valid_clusters += 1
            
            self.get_logger().info(f"Cluster {label}: Valid cone extracted at ({x_centroid:.2f}, {y_centroid:.2f})")
    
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
        except Exception as e:
            self.get_logger().error(f"Feature extraction error: {e}")
            return None
    
    def print_stats(self):
        """Print extraction statistics"""
        self.get_logger().info(f"=== EXTRACTION STATS ===")
        self.get_logger().info(f"Frames processed: {self.frame_count}")
        self.get_logger().info(f"Total points: {self.total_points}")
        self.get_logger().info(f"Total clusters: {self.total_clusters}")
        self.get_logger().info(f"Valid cones extracted: {self.valid_clusters}")

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 training_data_extractor_debug.py <rosbag_path1> [rosbag_path2] ...")
        return
    
    rosbag_paths = sys.argv[1:]
    output_csv = 'cone_training_data_debug.csv'
    
    rclpy.init()
    
    with open(output_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        
        # Write header
        header = ['x', 'y'] + [f'bin_{i}' for i in range(32)] + \
                [f'diff_{i}' for i in range(31)] + ['label']
        writer.writerow(header)
        
        extractor = TrainingDataExtractorDebug(writer)
        
        # Process each rosbag
        for bag_path in rosbag_paths:
            print(f"Processing {bag_path}...")
            
            cmd = f'ros2 bag play {bag_path} --clock'
            process = subprocess.Popen(shlex.split(cmd))
            
            while process.poll() is None:
                rclpy.spin_once(extractor, timeout_sec=0.1)
            
            process.wait()
            print(f"Finished processing {bag_path}")
        
        extractor.print_stats()
        extractor.destroy_node()
    
    rclpy.shutdown()
    print(f"Debug training data saved to {output_csv}")

if __name__ == '__main__':
    main()
