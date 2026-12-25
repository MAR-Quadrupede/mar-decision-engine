import time
import unittest

from imu_fusion import IMUFusion

from fsm import DecisionFSM
from navigator import Navigator
from world_model import WorldModel


class ImuCalibrationTest(unittest.TestCase):
    def test_timeout_does_not_certify_tilted_imu(self):
        fusion = IMUFusion(calibration_samples=2, calibration_timeout_s=0)
        now = time.time() - .2
        for i in range(3):
            fusion.feed(dict(gyro=[0, 0, 0], acc=[16000, 0, 0], timestamp=now+i*.01))
        self.assertFalse(fusion.calibrated)
        self.assertIsNone(fusion.latest())
        for i in range(3, 5):
            fusion.feed(dict(gyro=[0, 0, 0], acc=[0, 0, 16384], timestamp=now+i*.01))
        self.assertTrue(fusion.calibrated)


class PerceptionSafetyTest(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        self.world = WorldModel()
        self.fsm = DecisionFSM()

    def ingest(self, topic, **payload):
        payload.setdefault('timestamp', self.now)
        self.world.ingest('mar/' + topic, payload, self.now)

    def command(self):
        return self.fsm.update(self.world.snapshot(self.now))[0]

    def ready(self):
        self.ingest('lidar/telemetry', simulated=False, front_distance_m=2.5)
        self.ingest('vision/detections', depth_trustworthy=True, target_dist_cm=210)
        self.ingest('hardware/status', motion_connected=True)
        self.world.set_imu(dict(roll=0, pitch=0, calibrated=True), self.now)

    def test_cold_start(self):
        self.assertEqual(self.command(), 'CMD:STOP')
        self.assertFalse(Navigator().escape_possible(self.world.snapshot(self.now)))

    def test_missing_or_untrusted_data(self):
        for fault in ('blind', 'simulated', 'stale', 'imu', 'motion'):
            with self.subTest(fault=fault):
                self.setUp()
                self.ready()
                self.now += .1
                if fault == 'blind':
                    self.ingest('vision/detections', depth_trustworthy=False, target_dist_cm=300)
                elif fault == 'simulated':
                    self.ingest('lidar/telemetry', simulated=True, front_distance_m=4)
                elif fault == 'stale':
                    self.now += 2
                elif fault == 'imu':
                    self.world.set_imu(dict(roll=float('nan'), pitch=0, calibrated=True), self.now)
                else:
                    self.ingest('hardware/status', motion_connected='false')
                self.assertEqual(self.command(), 'CMD:STOP')

    def test_lidar_units_and_frontal_minimum(self):
        self.ready()
        self.now += .1
        self.ingest('lidar/telemetry', simulated=False,
                    front_distance_m=.30, sector_mins={'Fronte': 2.5})
        snap = self.world.snapshot(self.now)
        self.assertEqual(snap.front_reliable_cm, 30)
        self.assertEqual(self.command(), 'CMD:STOP')

    def test_old_vision_packet_cannot_refresh_invalid_depth(self):
        self.ready()
        self.now += .2
        self.ingest('vision/detections', depth_trustworthy=False, target_dist_cm=300)
        self.ingest('vision/detections', timestamp=self.now-.1,
                    depth_trustworthy=True, target_dist_cm=210)
        self.assertEqual(self.command(), 'CMD:STOP')

    def test_healthy_then_stereo_obstacle(self):
        self.ready()
        self.assertTrue(self.command().startswith('CMD:FORWARD'))
        self.now += .1
        self.ingest('vision/detections', depth_trustworthy=True, target_dist_cm=30)
        self.assertEqual(self.command(), 'CMD:STOP')
