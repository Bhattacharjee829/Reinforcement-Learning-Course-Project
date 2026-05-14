"""world_config.py — shared map layout for both env and abstract MDP."""

class WorldConfig:
    def __init__(self):
        self.width  = 100.0
        self.height = 100.0
        self.start  = (5.0, 5.0)
        self.goal   = (90.0, 90.0)
        self.wind   = (0.3, -0.2)   # constant wind vector (set to (0,0) to disable)

        # (x0, y0, x1, y1) rectangles
        self.obstacles = [
            (20.0, 10.0, 35.0, 40.0),
            (50.0, 20.0, 65.0, 55.0),
            (70.0, 60.0, 90.0, 80.0),
            (10.0, 60.0, 30.0, 75.0),
            (40.0, 70.0, 55.0, 85.0),
        ]
        self.low_info_zones = [
            (35.0, 40.0, 50.0, 60.0),
            (65.0, 10.0, 90.0, 30.0),
        ]
        self.high_info_zones = [
            (0.0,  40.0, 20.0, 60.0),
            (65.0, 55.0, 90.0, 60.0),
        ]

    def get_zone(self, x, y):
        for (x0, y0, x1, y1) in self.high_info_zones:
            if x0 <= x <= x1 and y0 <= y <= y1:
                return "high_info"
        for (x0, y0, x1, y1) in self.low_info_zones:
            if x0 <= x <= x1 and y0 <= y <= y1:
                return "low_info"
        return "free"

    def get_perception_quality(self, x, y):
        zone = self.get_zone(x, y)
        return {"high_info": 1.0, "free": 0.5, "low_info": 0.1}[zone]

    def is_obstacle(self, x, y):
        return any(x0 <= x <= x1 and y0 <= y <= y1 for (x0, y0, x1, y1) in self.obstacles)
