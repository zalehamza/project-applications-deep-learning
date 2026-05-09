"""
Agent de conduite autonome pour CARLA.
Charge le modele entraine et controle le vehicule en temps reel.
"""

import sys
import time
import numpy as np
import torch
import cv2

try:
    import carla
except ImportError:
    print("CARLA non installe.")
    sys.exit(1)

from model import get_model
import albumentations as A
from albumentations.pytorch import ToTensorV2


class AutonomousDriver:
    """Agent de conduite autonome utilisant le modele CNN."""
    
    def __init__(self, model_path, model_name='nvidia', device='cuda'):
        self.device = device
        self.model = get_model(model_name)
        self.model.load_state_dict(
            torch.load(model_path, map_location=device, weights_only=True)
        )
        self.model.to(device)
        self.model.eval()
        
        self.transform = A.Compose([
            A.Resize(66, 200),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])
        
        self.current_image = None
        self.client = None
        self.world = None
        self.vehicle = None
        self.camera = None
    
    def connect(self, host='localhost', port=2000):
        self.client = carla.Client(host, port)
        self.client.set_timeout(10.0)
        self.world = self.client.get_world()
        print("Connecte a CARLA")
    
    def spawn_vehicle(self):
        bp_lib = self.world.get_blueprint_library()
        vehicle_bp = bp_lib.filter('vehicle.tesla.model3')[0]
        spawn_point = self.world.get_map().get_spawn_points()[0]
        self.vehicle = self.world.spawn_actor(vehicle_bp, spawn_point)
        
        # Camera
        cam_bp = bp_lib.find('sensor.camera.rgb')
        cam_bp.set_attribute('image_size_x', '640')
        cam_bp.set_attribute('image_size_y', '480')
        cam_bp.set_attribute('fov', '110')
        cam_transform = carla.Transform(carla.Location(x=1.5, z=2.4))
        self.camera = self.world.spawn_actor(cam_bp, cam_transform, attach_to=self.vehicle)
        self.camera.listen(self._on_image)
        print("Vehicule et camera prets")
    
    def _on_image(self, image):
        array = np.frombuffer(image.raw_data, dtype=np.uint8)
        array = array.reshape((480, 640, 4))[:, :, :3]
        self.current_image = array
    
    @torch.no_grad()
    def predict(self, image):
        """Predit steering et throttle a partir d'une image."""
        # Recadrer (enlever ciel et capot)
        h = image.shape[0]
        cropped = image[int(h * 0.35):int(h * 0.875), :]
        
        # Transformer
        transformed = self.transform(image=cropped)['image']
        batch = transformed.unsqueeze(0).to(self.device)
        
        output = self.model(batch)
        steering = float(output[0, 0].clamp(-1, 1))
        throttle = float(output[0, 1].clamp(0, 1))
        return steering, throttle
    
    def drive(self, duration=120):
        """Conduite autonome pendant 'duration' secondes."""
        print(f"Conduite autonome pendant {duration}s...")
        start = time.time()
        frame = 0
        
        try:
            while time.time() - start < duration:
                self.world.tick()
                
                if self.current_image is None:
                    continue
                
                steering, throttle = self.predict(self.current_image)
                
                # Appliquer les commandes
                control = carla.VehicleControl()
                control.steer = steering
                control.throttle = throttle
                control.brake = 0.0
                
                # Freiner si le throttle est tres faible
                if throttle < 0.1:
                    control.brake = 0.3
                
                self.vehicle.apply_control(control)
                
                frame += 1
                if frame % 20 == 0:
                    vel = self.vehicle.get_velocity()
                    speed = 3.6 * np.sqrt(vel.x**2 + vel.y**2 + vel.z**2)
                    print(f"  Frame {frame} | Speed: {speed:.1f} km/h | "
                          f"Steer: {steering:.3f} | Throttle: {throttle:.3f}")
        
        except KeyboardInterrupt:
            print("Arret par l'utilisateur")
        finally:
            self.cleanup()
    
    def cleanup(self):
        if self.camera:
            self.camera.stop()
            self.camera.destroy()
        if self.vehicle:
            self.vehicle.destroy()
        print("Nettoyage termine")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, help='Chemin du modele')
    parser.add_argument('--duration', type=int, default=120)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    
    driver = AutonomousDriver(args.model, device=args.device)
    driver.connect()
    driver.spawn_vehicle()
    driver.drive(duration=args.duration)
