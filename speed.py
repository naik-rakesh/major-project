import cv2
import numpy as np
from time import time
from collections import defaultdict
from ultralytics.utils.checks import check_imshow
from ultralytics.utils.plotting import Annotator, colors

class SpeedEstimator:
    def __init__(self, names, reg_pts=None, view_img=False, line_thickness=2, spdl_dist_thresh=10):
        self.reg_pts = reg_pts if reg_pts else [(20, 400), (1260, 400)]
        self.names = names
        self.trk_history = defaultdict(list)
        self.view_img = view_img
        self.tf = line_thickness
        self.spd = {}
        self.trkd_ids = []
        self.spdl = spdl_dist_thresh
        self.trk_pt = {}
        self.trk_pp = {}
        self.env_check = check_imshow(warn=True)

    def _predict_traffic_condition(self):
        speeds = list(self.spd.values())
        if not speeds:
            return "No Vehicles", 0

        avg_speed = sum(speeds) / len(speeds)

        if avg_speed < 3:
            condition = "High Traffic"
        elif avg_speed < 30:
            condition = "Medium Traffic"
        else:
            condition = "Low Traffic"

        return condition, avg_speed

    def estimate_speed(self, im0, tracks):
        if not tracks or tracks[0].boxes.id is None:
            return im0

        boxes = tracks[0].boxes.xyxy.cpu()
        clss = tracks[0].boxes.cls.cpu().tolist()
        t_ids = tracks[0].boxes.id.int().cpu().tolist()
        annotator = Annotator(im0, line_width=self.tf)

        # Draw region line
        cv2.line(im0, self.reg_pts[0], self.reg_pts[1], (255, 0, 255), thickness=self.tf * 2)

        for box, t_id, cls in zip(boxes, t_ids, clss):
            track = self.trk_history[t_id]
            center = (float((box[0] + box[2]) / 2), float((box[1] + box[3]) / 2))
            track.append(center)

            if len(track) > 30:
                track.pop(0)

            pts = np.hstack(track).astype(np.int32).reshape((-1, 1, 2))
            speed_label = f"{int(self.spd[t_id])} km/h" if t_id in self.spd else self.names[int(cls)]
            color = colors(int(t_id), True)

            annotator.box_label(box, speed_label, color)
            cv2.polylines(im0, [pts], isClosed=False, color=color, thickness=self.tf)
            cv2.circle(im0, (int(center[0]), int(center[1])), self.tf * 2, color, -1)

            # Initialize time/position if not already
            if t_id not in self.trk_pt:
                self.trk_pt[t_id] = time()
                self.trk_pp[t_id] = center
                continue

            # Estimate speed
            if not self.reg_pts[0][0] < center[0] < self.reg_pts[1][0]:
                continue
            if abs(center[1] - self.reg_pts[1][1]) < self.spdl or abs(center[1] - self.reg_pts[0][1]) < self.spdl:
                if t_id not in self.trkd_ids:
                    self.trkd_ids.append(t_id)
                    t_diff = time() - self.trk_pt[t_id]
                    if t_diff > 0:
                        pixels_moved = abs(center[1] - self.trk_pp[t_id][1])
                        speed = (pixels_moved / t_diff) * 0.1  # Scale factor for km/h
                        self.spd[t_id] = speed

            # Update timestamp and position
            self.trk_pt[t_id] = time()
            self.trk_pp[t_id] = center

        # Predict traffic condition based on average speed
        traffic_condition, avg_speed = self._predict_traffic_condition()

        # Display on image
        cv2.putText(im0, f"Traffic: {traffic_condition}", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        cv2.putText(im0, f"Avg Speed: {int(avg_speed)} km/h", (30, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)

        return im0
