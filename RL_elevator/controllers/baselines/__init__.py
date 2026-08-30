from controllers.baselines.nearest_car import NearestCarController
from controllers.baselines.fcfs import FCFSController
from controllers.baselines.zoning import ZoningController
from controllers.baselines.collective_control import CollectiveControlController
from controllers.baselines.scan import ScanController

BASELINE_REGISTRY = {
    "nearest_car": NearestCarController,
    "fcfs": FCFSController,
    "zoning": ZoningController,
    "collective_control": CollectiveControlController,
    "scan": ScanController,
}