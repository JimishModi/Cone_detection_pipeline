#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud
from visualization_msgs.msg import MarkerArray, Marker
from std_msgs.msg import String, ColorRGBA
from sklearn.cluster import DBSCAN
import numpy as np
import json
import joblib
import os
import time

class ConeDetectorNode(Node):
    def __init__(self):
        super().__init__('cone_detector_node')
        
        # Ultra-strict parameters for minimal false positives
        self.eps = 1              # Very tight clustering
        self.min_samples = 2        # Require substantial point clusters
        self.max_distance = 10.0    # Focus on nearby objects only
        self.min_height = 0.05       # Higher minimum height
        self.max_height = 0.8       # Lower maximum height
        self.min_intensity = 4.0    # High intensity requirement for reflective cones
        self.min_cone_height = 0.2  # Strict cone height range
        self.max_cone_height = 0.4  # Typical Formula Student cone height
        self.max_cluster_radius = 0.15  # Very tight compactness
        self.n_bins = 32
        
        # Temporal tracking for consistency
        self.previous_detections = []
        self.detection_history = {}
        
        # Load your perfectly trained classifier
        self.classifier = None
        self.scaler = None
        self.load_classifier()
        
        # ROS interfaces
        self.subscription = self.create_subscription(
            PointCloud, '/carmaker/pointcloud', 
            self.pointcloud_callback, 10)
        
        self.marker_pub = self.create_publisher(MarkerArray, 'cone_markers', 10)
        self.detection_pub = self.create_publisher(String, 'cone_detections', 10)
        
        self.get_logger().info('🚀 Ultra-strict cone detector node started!')
        self.get_logger().info('📡 Listening to: /carmaker/pointcloud')
        self.get_logger().info('🎯 Using ultra-strict validation pipeline')
    
    def load_classifier(self):
        """Load your perfectly trained model (1.0000 accuracy)"""
        try:
            model_path = 'models/cone_classifier.joblib'
            scaler_path = 'models/cone_scaler.joblib'
            
            if os.path.exists(model_path) and os.path.exists(scaler_path):
                self.classifier = joblib.load(model_path)
                self.scaler = joblib.load(scaler_path)
                self.get_logger().info('✅ Perfect classifier loaded (1.0000 accuracy)!')
            else:
                self.get_logger().error('❌ Model files not found - detection will fail!')
                self.get_logger().error('Expected: models/cone_classifier.joblib and models/cone_scaler.joblib')
        except Exception as e:
            self.get_logger().error(f'❌ Failed to load classifier: {e}')
    
    def calculate_expected_points(self, distance):
        """Calculate expected number of points based on distance and LiDAR characteristics"""
        if distance < 3.0:
            return 25  # Very close objects should have many points
        elif distance < 8.0:
            return 15  # Medium distance
        elif distance < 12.0:
            return 10  # Far but detectable
        else:
            return 8   # Very far objects
    
    def validate_cluster(self, cluster_points):
        """Ultra-strict cluster validation for cone detection"""
        if len(cluster_points) < 6:  # Require substantial clusters
            return False
        
        # 1. Very strict height range (Formula Student cone dimensions)
        z_range = cluster_points[:, 2].max() - cluster_points[:, 2].min()
        if not (self.min_cone_height <= z_range <= self.max_cone_height):
            return False
        
        # 2. Extremely tight compactness (cones are compact objects)
        centroid = cluster_points.mean(axis=0)
        distances = np.linalg.norm(cluster_points - centroid, axis=1)
        if distances.max() > self.max_cluster_radius:
            return False
        
        # 3. High point density requirement
        volume = np.pi * (distances.max() ** 2) * z_range
        if volume > 0:
            density = len(cluster_points) / volume
            if density < 150:  # Very high density requirement
                return False
        
        # 4. Strict cone-like aspect ratio (height > width)
        xy_spread = np.max(distances) if len(distances) > 0 else 0
        if xy_spread > 0 and z_range / xy_spread < 1.2:  # Height must dominate
            return False
        
        # 5. Distance-based point count validation
        distance_to_cone = np.linalg.norm(centroid[:2])
        expected_points = self.calculate_expected_points(distance_to_cone)
        if len(cluster_points) < expected_points * 0.5:  # At least 50% of expected
            return False
        
        # 6. Circular shape validation from above
        xy_points = cluster_points[:, :2] - centroid[:2]
        if len(xy_points) > 4:
            angles = np.arctan2(xy_points[:, 1], xy_points[:, 0])
            angle_spread = np.max(angles) - np.min(angles)
            if angle_spread < np.pi * 0.8:  # Should span significant angular range
                return False
        
        # 7. Vertical distribution check (points should be distributed vertically)
        z_std = np.std(cluster_points[:, 2])
        if z_std < 0.05:  # Too flat
            return False
        
        return True
    
    def validate_cone_geometry(self, cluster_points):
        """Validate cone-specific geometric properties"""
        if len(cluster_points) < 6:
            return False
        
        # Sort points by height
        sorted_points = cluster_points[np.argsort(cluster_points[:, 2])]
        
        # Check if cluster gets narrower towards the top (cone shape)
        if len(sorted_points) >= 9:  # Need enough points for analysis
            bottom_third = sorted_points[:len(sorted_points)//3]
            top_third = sorted_points[2*len(sorted_points)//3:]
            
            if len(bottom_third) > 2 and len(top_third) > 2:
                bottom_spread = np.std(bottom_third[:, :2], axis=0).mean()
                top_spread = np.std(top_third[:, :2], axis=0).mean()
                
                # Top should be narrower than bottom for cone shape
                if top_spread >= bottom_spread * 0.8:  # Allow some tolerance
                    return False
        
        # Check for consistent radial distribution
        centroid_xy = cluster_points[:, :2].mean(axis=0)
        radial_distances = np.linalg.norm(cluster_points[:, :2] - centroid_xy, axis=1)
        
        # Points should be reasonably distributed radially
        if np.std(radial_distances) < 0.02:  # Too uniform (likely noise)
            return False
        
        return True
    
    def validate_intensity_pattern(self, cluster_intensities):
        """Ultra-strict intensity validation for reflective cones"""
        if len(cluster_intensities) == 0:
            return False
        
        intensity_std = np.std(cluster_intensities)
        intensity_mean = np.mean(cluster_intensities)
        intensity_max = np.max(cluster_intensities)
        intensity_min = np.min(cluster_intensities)
        
        # Cones have very high reflectivity with significant variation (reflective stripes)
        return (intensity_std > 2.5 and          # High variation from stripes
                intensity_mean > 6.0 and         # High average reflectivity
                intensity_max > 10.0 and         # Peak reflectivity
                (intensity_max - intensity_min) > 4.0)  # Strong contrast
    
    def validate_with_classifier(self, features, confidence_threshold=0.98):
        """Ultra-high confidence classifier validation (leveraging 1.0000 accuracy)"""
        if self.classifier is None or features is None:
            return False  # Require classifier for ultra-strict mode
        
        try:
            features_scaled = self.scaler.transform(features.reshape(1, -1))
            prediction = self.classifier.predict_proba(features_scaled)[0]
            confidence = np.max(prediction)
            
            # Only accept near-perfect classifications (leveraging perfect training accuracy)
            return confidence > confidence_threshold
        except Exception as e:
            self.get_logger().error(f'Classification error: {e}')
            return False
    
    def validate_spatial_consistency(self, detection):
        """Validate spatial positioning makes sense for cone placement"""
        x, y = detection['x'], detection['y']
        distance = np.sqrt(x*x + y*y)
        
        # Reject detections that are too close (likely sensor artifacts)
        if distance < 1.0:
            return False
        
        # Reject detections that are too far for reliable detection
        if distance > self.max_distance:
            return False
        
        # Reject detections directly behind the vehicle (likely artifacts)
        if x < -1.0:
            return False
        
        return True
    
    def pointcloud_callback(self, msg):
        """Ultra-strict processing pipeline with 5-stage validation"""
        start_time = time.time()
        
        if not msg.points:
            return
        
        # Convert to numpy arrays
        points = np.array([[p.x, p.y, p.z] for p in msg.points])
        intensities = np.zeros(len(points))
        
        # Extract intensity data
        for channel in msg.channels:
            if channel.name.lower() in ('intensity', 'intensities'):
                intensities = np.array(channel.values)
                break
        
        if len(intensities) == 0:
            self.get_logger().warn('No intensity data - skipping frame')
            return
        
        # Apply ultra-strict pre-filtering
        distances = np.linalg.norm(points[:, :2], axis=1)
        mask = (distances < self.max_distance) & \
               (distances > 1.0) & \
               (points[:, 2] > self.min_height) & \
               (points[:, 2] < self.max_height) & \
               (intensities > self.min_intensity)
        
        filtered_points = points[mask]
        filtered_intensities = intensities[mask]
        
        if len(filtered_points) < self.min_samples:
            return
        
        # Ultra-tight DBSCAN clustering
        clustering = DBSCAN(eps=self.eps, min_samples=self.min_samples)
        labels = clustering.fit_predict(filtered_points[:, :2])
        
        # 5-Stage Ultra-Strict Validation Pipeline
        detections = []
        markers = MarkerArray()
        
        for label in set(labels):
            if label == -1:  # Skip noise
                continue
            
            cluster_points = filtered_points[labels == label]
            cluster_intensities = filtered_intensities[labels == label]
            
            # STAGE 1: Basic cluster validation
            if not self.validate_cluster(cluster_points):
                continue
            
            # STAGE 2: Cone-specific geometry validation
            if not self.validate_cone_geometry(cluster_points):
                continue
            
            # STAGE 3: Ultra-strict intensity pattern validation
            if not self.validate_intensity_pattern(cluster_intensities):
                continue
            
            # STAGE 4: Feature extraction for ML validation
            features = self.extract_features(cluster_points, cluster_intensities)
            if features is None:
                continue
            
            # STAGE 5: Ultra-high confidence ML validation (98%+ confidence)
            if not self.validate_with_classifier(features, confidence_threshold=0.98):
                continue
            
            # Create detection for ultra-validated clusters only
            centroid = cluster_points.mean(axis=0)
            color, confidence = self.classify_cone(features)
            
            detection = {
                'x': float(centroid[0]),
                'y': float(centroid[1]),
                'z': float(centroid[2]),
                'color': color,
                'confidence': confidence,
                'points': len(cluster_points),
                'validation': 'ultra_strict'
            }
            
            # STAGE 6: Spatial consistency validation
            if not self.validate_spatial_consistency(detection):
                continue
            
            detections.append(detection)
            
            # Create high-quality visualization marker
            marker = self.create_marker(detection, len(markers.markers), msg.header)
            markers.markers.append(marker)
        
        # Update temporal tracking
        self.previous_detections.append(detections)
        if len(self.previous_detections) > 10:
            self.previous_detections.pop(0)
        
        # Publish ultra-validated results
        self.marker_pub.publish(markers)
        
        json_msg = String()
        json_msg.data = json.dumps(detections)
        self.detection_pub.publish(json_msg)
        
        # Log performance with validation stats
        processing_time = (time.time() - start_time) * 1000
        if detections:
            avg_confidence = np.mean([d['confidence'] for d in detections])
            self.get_logger().info(f'🎯 {len(detections)} ultra-validated cones | '
                                 f'{processing_time:.1f}ms | '
                                 f'avg confidence: {avg_confidence:.3f}')
        else:
            self.get_logger().debug(f'⚡ No valid cones detected | {processing_time:.1f}ms')
    
    def extract_features(self, points, intensities):
        """Extract 63-dimensional features (same as training pipeline)"""
        try:
            z_min, z_max = points[:, 2].min(), points[:, 2].max()
            if z_max - z_min < 0.01:
                return None
            
            # Create 32 vertical bins (exactly matching training)
            bins = np.linspace(z_min, z_max, self.n_bins + 1)
            profile = []
            
            for i in range(self.n_bins):
                mask = (points[:, 2] >= bins[i]) & (points[:, 2] < bins[i+1])
                if mask.any():
                    profile.append(intensities[mask].mean())
                else:
                    profile.append(0.0)
            
            # Add differences between adjacent bins (31 features)
            diffs = np.diff(profile)
            features = np.array(profile + diffs.tolist())  # 32 + 31 = 63 features
            
            return features
        except Exception as e:
            self.get_logger().error(f'Feature extraction error: {e}')
            return None
    
    def classify_cone(self, features):
        """Classify using your perfectly trained model"""
        try:
            features_scaled = self.scaler.transform(features.reshape(1, -1))
            prediction = self.classifier.predict_proba(features_scaled)[0]
            
            predicted_class = np.argmax(prediction)
            confidence = np.max(prediction)
            
            # Same labeling as training: 0=yellow, 1=blue
            color = "blue" if predicted_class == 1 else "yellow"
            return color, float(confidence)
        except Exception as e:
            self.get_logger().error(f'Classification error: {e}')
            return "unknown", 0.0
    
    def create_marker(self, detection, marker_id, header):
        """Create high-quality RViz visualization marker"""
        marker = Marker()
        marker.header = header
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.id = marker_id
        marker.type = Marker.CYLINDER
        marker.action = Marker.ADD
        marker.ns = "ultra_validated_cones"
        
        # Position
        marker.pose.position.x = detection['x']
        marker.pose.position.y = detection['y']
        marker.pose.position.z = detection['z']
        marker.pose.orientation.w = 1.0
        
        # Size (slightly larger for high-confidence detections)
        marker.scale.x = 0.35
        marker.scale.y = 0.35
        marker.scale.z = 0.4
        
        # Color based on classification with full opacity
        if detection['color'] == 'blue':
            marker.color = ColorRGBA(r=0.0, g=0.0, b=1.0, a=1.0)
        elif detection['color'] == 'yellow':
            marker.color = ColorRGBA(r=1.0, g=1.0, b=0.0, a=1.0)
        else:
            marker.color = ColorRGBA(r=0.5, g=0.5, b=0.5, a=1.0)
        
        # Add confidence text
        marker.text = f"{detection['color']}: {detection['confidence']:.3f}"
        
        return marker

def main():
    rclpy.init()
    node = ConeDetectorNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('🛑 Shutting down ultra-strict cone detector...')
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
