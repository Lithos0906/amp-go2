
from isaaclab.utils import configclass
from .velocity_env_cfg import RobotEnvCfg, RobotPlayEnvCfg


@configclass
class VelocityAmpEnvCfg(RobotEnvCfg):
    pass


@configclass
class VelocityAmpPlayEnvCfg(RobotPlayEnvCfg):
    pass
