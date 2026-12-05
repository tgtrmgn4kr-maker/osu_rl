from OsuEnv import Osu_Env
from test.reset_handler import ResetHandler

env = Osu_Env()
reset_handler = ResetHandler()
# reset_handler.send_reset_request()
env.reset()
