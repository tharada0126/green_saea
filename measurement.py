
class Measurement:
    def __init__(self):
        self.measure_result = {
            "evaluation": {
            "pkg": 0,
            "dram": 0,
            "duration": 0
            },
            "training": {
            "pkg": 0,
            "dram": 0,
            "duration": 0
            },
            "prediction": {
            "pkg": 0,
            "dram": 0,
            "duration": 0
            },
            "initialization": { 
            "pkg": 0,
            "dram": 0,
            "duration": 0
            },
            "update": {
            "pkg": 0,
            "dram": 0,
            "duration": 0
            },
        }
        self.peak = None
    
    def update(self, name, measure):
        self.measure_result[name]["pkg"] += measure.result.pkg[0] if measure.result.pkg is not None else 0
        self.measure_result[name]["dram"] += measure.result.dram[0] if measure.result.dram is not None else 0
        self.measure_result[name]["duration"] += measure.result.duration if measure.result.duration is not None else 0
    