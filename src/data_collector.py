"""
Script de collecte de donnees depuis le simulateur CARLA.

Ce script connecte a CARLA, configure un vehicule avec des cameras,
et enregistre les images + commandes de conduite dans un CSV.

Prerequis:
    - CARLA 0.9.15 demarre (CarlaUE4.exe)
    - pip install carla==0.9.15
"""

import os
import sys
import csv
import time
import random
import numpy as np

try:
    import carla
except ImportError:
    print("CARLA non installe. Installer avec: pip install carla==0.9.15")
    print("Et lancer CarlaUE4.exe avant d'executer ce script.")
    sys.exit(1)

import cv2
from datetime import datetime


class CARLADataCollector:
    """
    Collecteur de donnees pour CARLA.
    
    Connecte au simulateur, spawn un vehicule avec cameras,
    active le pilote automatique et enregistre les donnees.
    """
    
    def __init__(self, host='localhost', port=2000, 
                 save_dir='data/raw', img_width=640, img_height=480):
        self.host = host
        self.port = port
        self.save_dir = save_dir
        self.img_width = img_width
        self.img_height = img_height
        
        # Creer les repertoires
        os.makedirs(os.path.join(save_dir, 'center'), exist_ok=True)
        os.makedirs(os.path.join(save_dir, 'left'), exist_ok=True)
        os.makedirs(os.path.join(save_dir, 'right'), exist_ok=True)
        
        # Etat interne
        self.client = None
        self.world = None
        self.vehicle = None
        self.sensors = []
        self.current_frame = {}
        self.csv_file = None
        self.csv_writer = None
        self.frame_count = 0
    
    def connect(self):
        """Connexion au serveur CARLA."""
        print(f"Connexion a CARLA ({self.host}:{self.port})...")
        self.client = carla.Client(self.host, self.port)
        self.client.set_timeout(10.0)
        self.world = self.client.get_world()
        
        # Mode synchrone pour des donnees coherentes
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.05  # 20 FPS
        self.world.apply_settings(settings)
        
        print(f"Connecte! Map: {self.client.get_world().get_map().name}")
    
    def spawn_vehicle(self):
        """Spawn un vehicule aleatoire."""
        blueprint_library = self.world.get_blueprint_library()
        vehicle_bp = blueprint_library.filter('vehicle.tesla.model3')[0]
        
        spawn_points = self.world.get_map().get_spawn_points()
        spawn_point = random.choice(spawn_points)
        
        self.vehicle = self.world.spawn_actor(vehicle_bp, spawn_point)
        print(f"Vehicule spawne: {vehicle_bp.id}")
        return self.vehicle
    
    def setup_cameras(self):
        """Configure 3 cameras (centre, gauche, droite)."""
        bp_lib = self.world.get_blueprint_library()
        camera_bp = bp_lib.find('sensor.camera.rgb')
        camera_bp.set_attribute('image_size_x', str(self.img_width))
        camera_bp.set_attribute('image_size_y', str(self.img_height))
        camera_bp.set_attribute('fov', '110')
        
        camera_configs = {
            'center': carla.Transform(carla.Location(x=1.5, z=2.4)),
            'left': carla.Transform(
                carla.Location(x=1.5, y=-0.5, z=2.4),
                carla.Rotation(yaw=-15)
            ),
            'right': carla.Transform(
                carla.Location(x=1.5, y=0.5, z=2.4),
                carla.Rotation(yaw=15)
            ),
        }
        
        for name, transform in camera_configs.items():
            camera = self.world.spawn_actor(camera_bp, transform, attach_to=self.vehicle)
            camera.listen(lambda image, n=name: self._on_image(image, n))
            self.sensors.append(camera)
            print(f"Camera '{name}' configuree")
    
    def _on_image(self, image, camera_name):
        """Callback quand une image est recue."""
        array = np.frombuffer(image.raw_data, dtype=np.uint8)
        array = array.reshape((self.img_height, self.img_width, 4))[:, :, :3]
        self.current_frame[camera_name] = array
    
    def start_recording(self, duration_seconds=300, use_autopilot=True):
        """
        Demarre l'enregistrement des donnees.
        
        Args:
            duration_seconds: Duree d'enregistrement
            use_autopilot: Utiliser le pilote automatique CARLA
        """
        if use_autopilot:
            self.vehicle.set_autopilot(True)
            print("Pilote automatique active")
        
        # Ouvrir le fichier CSV
        csv_path = os.path.join(self.save_dir, 'driving_log.csv')
        self.csv_file = open(csv_path, 'w', newline='')
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow([
            'center_image', 'left_image', 'right_image',
            'steering', 'throttle', 'brake', 'speed'
        ])
        
        print(f"Enregistrement demarre ({duration_seconds}s)...")
        start_time = time.time()
        
        try:
            while time.time() - start_time < duration_seconds:
                self.world.tick()
                
                # Attendre que toutes les cameras aient capture
                if len(self.current_frame) < 3:
                    continue
                
                # Recuperer les commandes du vehicule
                control = self.vehicle.get_control()
                velocity = self.vehicle.get_velocity()
                speed = 3.6 * np.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2)
                
                # Sauvegarder les images
                timestamp = f"{self.frame_count:06d}"
                paths = {}
                for cam_name in ['center', 'left', 'right']:
                    if cam_name in self.current_frame:
                        filename = f"{timestamp}.png"
                        filepath = os.path.join(self.save_dir, cam_name, filename)
                        cv2.imwrite(filepath, self.current_frame[cam_name])
                        paths[cam_name] = os.path.join(cam_name, filename)
                
                # Ecrire dans le CSV
                self.csv_writer.writerow([
                    paths.get('center', ''),
                    paths.get('left', ''),
                    paths.get('right', ''),
                    f"{control.steer:.6f}",
                    f"{control.throttle:.6f}",
                    f"{control.brake:.6f}",
                    f"{speed:.2f}"
                ])
                
                self.frame_count += 1
                self.current_frame.clear()
                
                if self.frame_count % 100 == 0:
                    elapsed = time.time() - start_time
                    print(f"  Frame {self.frame_count} | "
                          f"Temps: {elapsed:.0f}s | "
                          f"Speed: {speed:.1f} km/h | "
                          f"Steer: {control.steer:.3f}")
        
        except KeyboardInterrupt:
            print("\nEnregistrement interrompu par l'utilisateur")
        
        finally:
            self.csv_file.close()
            print(f"\nEnregistrement termine: {self.frame_count} frames sauvegardees")
            print(f"CSV: {csv_path}")
    
    def cleanup(self):
        """Nettoie les acteurs CARLA."""
        for sensor in self.sensors:
            sensor.stop()
            sensor.destroy()
        if self.vehicle:
            self.vehicle.destroy()
        
        # Restaurer le mode asynchrone
        settings = self.world.get_settings()
        settings.synchronous_mode = False
        self.world.apply_settings(settings)
        print("Nettoyage termine")


def collect_data(duration=300, save_dir='data/raw'):
    """Fonction principale de collecte."""
    collector = CARLADataCollector(save_dir=save_dir)
    try:
        collector.connect()
        collector.spawn_vehicle()
        collector.setup_cameras()
        collector.start_recording(duration_seconds=duration)
    finally:
        collector.cleanup()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--duration', type=int, default=300)
    parser.add_argument('--save-dir', type=str, default='data/raw')
    args = parser.parse_args()
    collect_data(duration=args.duration, save_dir=args.save_dir)
