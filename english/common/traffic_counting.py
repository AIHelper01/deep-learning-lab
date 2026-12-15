# One frame gives boxes. Keep track IDs across frames to turn movement into crossing events.
"""Count vehicles in images and in tracked video frames for the traffic-counting lesson.

Detection alone answers "how many vehicles are visible in this picture". Traffic flow answers
"how many distinct vehicles passed a line over time", which needs a stable tracker ID per
vehicle plus a crossing test. These helpers are deliberately small and dependency-free so the
notebook can show every step.
"""
from collections import Counter, defaultdict
from csv import DictReader
from math import hypot, isfinite
from pathlib import Path

VEHICLE_CLASSES = ('truck', 'bicycle', 'bus', 'car', 'motorcycle')


def ground_truth_counts(image, names):
    """Return the ``{class name: count}`` annotation tally for one YOLO image.

    A YOLO export keeps ``images/`` and ``labels/`` as sibling folders, so the label is
    looked up there first; the file beside the image is only a flat-layout fallback.
    """
    image = Path(image)
    candidates = (image.parent.parent / 'labels' / (image.stem + '.txt'),
                  image.with_name(image.stem + '.txt'))
    counter = Counter()
    for path in candidates:
        if not path.is_file():
            continue
        for line in path.read_text(encoding='utf-8').splitlines():
            fields = line.split()
            if len(fields) >= 5 and fields[0].lstrip('-').isdigit():
                counter[str(names[int(fields[0])])] += 1
        break
    return dict(counter)


def tally_predictions(boxes, names, vehicle_classes=VEHICLE_CLASSES):
    """Return per-class counts and the total for one detected image.

    Only configured vehicle classes are tallied, so a model that also knows pedestrians or
    traffic signs cannot inflate a traffic figure.
    """
    detected = {str(names[int(cls)]).strip().lower() for cls in boxes.cls.tolist()}
    unused = sorted(detected - set(vehicle_classes))
    counter = Counter()
    for cls, confidence in zip(boxes.cls.tolist(), boxes.conf.tolist()):
        label = str(names[int(cls)]).strip().lower()
        if label in vehicle_classes:
            counter[label] += 1
    return {'per_class': dict(counter), 'total': sum(counter.values()),
            'non_vehicle_classes_detected': unused}


def side(point, line):
    """Signed side of a point relative to the segment ``((x0, y0), (x1, y1))``."""
    (x0, y0), (x1, y1) = line
    return (x1 - x0) * (point[1] - y0) - (y1 - y0) * (point[0] - x0)


class LineCrossingCounter:
    """Count each tracked vehicle the first time its anchor crosses a counting line.

    The anchor is the bottom-centre of the box, i.e. where the vehicle touches the road, which
    behaves better than the box centre on perspective views. The first effective crossing of
    each track counts once in its observed direction. Contacts with the line are neutral.
    A change of side counts only when the motion intersects the segment between endpoints.
    """

    def __init__(self, line, vehicle_classes=VEHICLE_CLASSES, *, deadband_px=1.0):
        self.line = line
        (x0, y0), (x1, y1) = line
        self.line_length = hypot(x1 - x0, y1 - y0)
        if not isfinite(self.line_length) or self.line_length == 0:
            raise ValueError("The counting line must have two distinct finite endpoints.")
        if not isfinite(deadband_px) or deadband_px < 0:
            raise ValueError("Use a finite, nonnegative dead band.")
        self.deadband_px = deadband_px
        self.observed = set()
        self.vehicle_classes = set(vehicle_classes)
        self.previous = {}
        self.counted = {}
        self.per_class = defaultdict(Counter)
        self.last_event = {}
        self.events = []
        self.direction_names = {+1: 'forward', -1: 'backward'}

    def update(self, frame_index, timestamp, boxes, names):
        """Feed one tracked frame and return the counts produced so far."""
        for box in boxes:
            if box.id is None:
                continue  # Untracked detections have no stable identity to deduplicate on.
            cls, confidence, track_id = int(box.cls.item()), float(box.conf.item()), int(box.id.item())
            label = str(names[cls]).strip().lower()
            if label not in self.vehicle_classes:
                continue
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            # Use the bottom middle of a box as the point where the vehicle meets the road.
            anchor = ((x1 + x2) / 2, y2)
            self.observed.add(track_id)
            # Divide by line length to get a signed distance in pixels.
            distance = side(anchor, self.line) / self.line_length
            if abs(distance) <= self.deadband_px:
                continue  # Keep the last known side while the anchor is on the line.
            current = 1 if distance > 0 else -1
            previous = self.previous.get(track_id)
            self.previous[track_id] = (current, anchor, distance)
            # The first position gives no crossing, and an already counted ID is not counted again.
            if track_id in self.counted or previous is None:
                continue
            previous_side, previous_anchor, previous_distance = previous
            if previous_side == current:
                continue
            # Interpolate between the two stable positions to find the intersection.
            # A change of side on the infinite extension is not a segment crossing.
            t = previous_distance / (previous_distance - distance)
            ix = previous_anchor[0] + t * (anchor[0] - previous_anchor[0])
            iy = previous_anchor[1] + t * (anchor[1] - previous_anchor[1])
            (x0, y0), (x1, y1) = self.line
            fraction = ((ix - x0) * (x1 - x0) + (iy - y0) * (y1 - y0)) / self.line_length**2
            if not -1e-9 <= fraction <= 1 + 1e-9:
                continue
            self.counted[track_id] = current
            self.per_class[current][label] += 1
            event = {'class': label, 'track_id': track_id, 'frame': frame_index,
                     'timestamp': timestamp, 'direction': self.direction_names[current]}
            self.events.append(event)
            self.last_event[current] = event
        return self.summary()

    def summary(self):
        """Return direction totals, per-class breakdowns and the unique vehicle count."""
        result = {}
        for direction, label in self.direction_names.items():
            classes = {k: v for k, v in self.per_class[direction].items()}
            result[label] = {'crossings': sum(classes.values()), 'per_class': classes}
        for direction, label in self.direction_names.items():
            if direction in self.last_event:
                result[label]['last_crossing'] = self.last_event[direction]
        result['unique_vehicles_seen'] = len(self.counted)  # legacy key: counted IDs, not all observations
        result['tracks_counted'] = len(self.counted)
        result['events'] = list(self.events)
        result['tracks_observed'] = len(self.observed)
        return result

    def vehicles_per_minute(self, fps, total_frames):
        """Convert crossings into a flow rate using the video's own frame rate."""
        duration_minutes = total_frames / fps / 60 if fps else 0
        total = sum(sum(self.per_class[d].values()) for d in self.direction_names)
        return {'duration_seconds': round(total_frames / fps, 2) if fps else None,
                'total_crossings': total,
                'vehicles_per_minute': round(total / duration_minutes, 1) if duration_minutes else None}

def count_video(model, video, line, *, conf=0.25, imgsz=416, device=None, tracker='bytetrack.yaml',
                vehicle_classes=VEHICLE_CLASSES, annotated_frames=(0, 40, 80), deadband_px=1.0):
    """Track one video and return line-crossing traffic counts plus a few annotated frames.

    The model may be a COCO pretrained or a course fine-tuned checkpoint; the tally always
    keeps only the configured vehicle classes. Annotated frames are returned as RGB arrays so
    a notebook can display them without a second pass over the video.
    """
    import cv2

    if device is None:
        import torch
        device = ("cuda" if torch.cuda.is_available()
                  else "mps" if torch.backends.mps.is_available()
                  else "cpu")
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f'OpenCV could not open the video: {video}')
    fps = capture.get(cv2.CAP_PROP_FPS)
    fps = fps if isfinite(fps) and fps > 0 else None
    width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    declared_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    wanted = {index for index in annotated_frames}
    counter = LineCrossingCounter(line, vehicle_classes=vehicle_classes, deadband_px=deadband_px)
    frames_read = 0
    samples = []
    # One streaming tracking pass: persist=True keeps tracker IDs across frames.
    for frame_index, result in enumerate(model.track(source=str(video), stream=True, persist=True,
                                                     conf=conf, imgsz=imgsz, device=device,
                                                     tracker=tracker, verbose=False)):
        counter.update(frame_index, frame_index / fps if fps else None, result.boxes, result.names)
        if frame_index in wanted:
            frame = result.plot()
            start, end = (tuple(round(value) for value in point) for point in line)
            cv2.line(frame, start, end, (0, 255, 255), 2)
            samples.append({'frame': frame_index, 'rgb': frame[:, :, ::-1].copy()})
        frames_read += 1
    if not frames_read:
        raise RuntimeError(f"No frames were decoded: {video}")
    summary = counter.summary()
    summary.update({'video': str(video), 'fps': round(fps, 2) if fps else None, 'frames_analysed': frames_read,
                    'declared_frames': declared_frames, 'frame_size': [width, height],
                    'counting_line': list(line), 'deadband_px': deadband_px})
    summary['flow'] = counter.vehicles_per_minute(fps, frames_read)
    return summary, samples

def select_traffic_video(custom, demo):
    """Return the user clip or the demo path; a bad explicit path must never fall back."""
    if custom is None:
        return Path(demo), True
    if not custom.strip():
        raise ValueError("TRAFFIC_VIDEO is empty; unset it to select the synthetic demo.")
    video = Path(custom).expanduser()
    if not video.is_file():
        raise FileNotFoundError(f"TRAFFIC_VIDEO does not name a readable file: {video}")
    return video, False


def crossing_comparison(summary, spawns):
    """Compare total, per direction, and per direction/class using signed errors."""
    directions = ("forward", "backward")
    truth = {direction: Counter() for direction in directions}
    for spawn in spawns:
        truth[spawn["direction"]][spawn["class"]] += 1
    rows = {}
    for key in (*directions, "total"):
        relevant = directions if key == "total" else (key,)
        actual = sum((Counter(summary[d]["per_class"]) for d in relevant), Counter())
        expected = sum((truth[d] for d in relevant), Counter())
        rows[key] = {
            "expected": sum(expected.values()), "predicted": sum(actual.values()),
            "error": sum(actual.values()) - sum(expected.values()),
            "per_class": {name: {"expected": expected[name], "predicted": actual[name],
                                 "error": actual[name] - expected[name]}
                          for name in sorted(expected.keys() | actual.keys())},
        }
    return rows


def image_count_errors(expected, predicted):
    """Absolute count error and absolute category-wise errors are different quantities."""
    names = expected.keys() | predicted.keys()
    return (abs(sum(expected.values()) - sum(predicted.values())),
            {name: abs(expected.get(name, 0) - predicted.get(name, 0)) for name in sorted(names)})


def load_crossing_annotations(path, frames_analysed, classes=VEHICLE_CLASSES):
    """Read human-labeled events from a CSV; the header alone declares zero events."""
    labels = []
    with Path(path).expanduser().open(newline='', encoding='utf-8-sig') as handle:
        reader = DictReader(handle)
        if reader.fieldnames != ['frame', 'direction', 'class']:
            raise ValueError('Expected CSV header: frame,direction,class')
        for row in reader:
            try:
                frame = int(row['frame'])
                direction = row['direction'].strip().lower()
                label = row['class'].strip().lower()
                if None in row or not 0 <= frame < frames_analysed:
                    raise ValueError
                if direction not in ('forward', 'backward') or label not in classes:
                    raise ValueError
            except (AttributeError, ValueError, TypeError) as exc:
                raise ValueError(f'Invalid crossing annotation on CSV line {reader.line_num}') from exc
            labels.append({'frame': frame, 'direction': direction, 'class': label})
    return labels


def match_crossing_events(predictions, annotations, tolerance_frames):
    """One-to-one event matching within the same class and direction, ordered by frame."""
    if tolerance_frames < 0:
        raise ValueError('Frame tolerance must be nonnegative')
    groups = {(row['direction'], row['class']) for row in [*predictions, *annotations]}
    matched, missed, extra = [], [], []
    for direction, label in sorted(groups):
        def in_order(rows):
            return sorted((r for r in rows if r['direction'] == direction and r['class'] == label),
                          key=lambda r: r['frame'])
        predicted, expected = in_order(predictions), in_order(annotations)
        i = j = 0
        while i < len(predicted) and j < len(expected):
            diff = predicted[i]['frame'] - expected[j]['frame']
            if diff < -tolerance_frames:
                extra.append(predicted[i])
                i += 1
            elif diff > tolerance_frames:
                missed.append(expected[j])
                j += 1
            else:
                matched.append({'predicted': predicted[i], 'expected': expected[j], 'frame_error': diff})
                i += 1
                j += 1
        extra.extend(predicted[i:])
        missed.extend(expected[j:])
    return {'tolerance_frames': tolerance_frames, 'matched': matched, 'missed': missed, 'extra': extra}
