# core/tracker.py

from collections import defaultdict
from typing import Dict, List, Tuple
import numpy as np

class SimpleFaceTracker:
    """
    Lightweight centroid-based multi-face tracker.
    Assigns persistent IDs to detected faces across frames.
    """

    def __init__(self, max_disappeared: int = 20):
        self.next_id = 0
        self.objects: Dict[int, np.ndarray] = {}       # id → centroid
        self.disappeared: Dict[int, int] = defaultdict(int)
        self.max_disappeared = max_disappeared

    def _centroid(self, box: Tuple[int, int, int, int]) -> np.ndarray:
        x, y, w, h = box
        return np.array([x + w // 2, y + h // 2])

    def update(
        self, boxes: List[Tuple[int, int, int, int]]
    ) -> Dict[int, Tuple[int, int, int, int]]:
        """
        Input:  list of detected bounding boxes this frame
        Output: {face_id: bounding_box}
        """
        if not boxes:
            for fid in list(self.disappeared):
                self.disappeared[fid] += 1
                if self.disappeared[fid] > self.max_disappeared:
                    del self.objects[fid]
                    del self.disappeared[fid]
            return {}

        centroids = [self._centroid(b) for b in boxes]

        if not self.objects:
            for c, b in zip(centroids, boxes):
                self.objects[self.next_id] = c
                self.disappeared[self.next_id] = 0
                self.next_id += 1
            return {fid: boxes[i] for i, fid in enumerate(self.objects)}

        # Match existing objects to new centroids by distance
        obj_ids = list(self.objects.keys())
        obj_centroids = list(self.objects.values())

        distances = np.linalg.norm(
            np.array(obj_centroids)[:, None] - np.array(centroids)[None, :],
            axis=2
        )

        rows = distances.min(axis=1).argsort()
        cols = distances.argmin(axis=1)[rows]

        matched_rows, matched_cols = set(), set()
        id_to_box = {}

        for r, c in zip(rows, cols):
            if r in matched_rows or c in matched_cols:
                continue
            fid = obj_ids[r]
            self.objects[fid] = centroids[c]
            self.disappeared[fid] = 0
            matched_rows.add(r)
            matched_cols.add(c)
            id_to_box[fid] = boxes[c]

        # Handle unmatched
        for r in range(len(obj_ids)):
            if r not in matched_rows:
                fid = obj_ids[r]
                self.disappeared[fid] += 1
                if self.disappeared[fid] > self.max_disappeared:
                    del self.objects[fid]
                    del self.disappeared[fid]

        for c in range(len(boxes)):
            if c not in matched_cols:
                self.objects[self.next_id] = centroids[c]
                self.disappeared[self.next_id] = 0
                id_to_box[self.next_id] = boxes[c]
                self.next_id += 1

        return id_to_box