from memory.reset_handler import ResetHandler
from OsuEnv import Osu_Env

env = Osu_Env()
reset_handler = ResetHandler()
# reset_handler.send_reset_request()
env.reset()
