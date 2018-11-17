
class Immortatron():
    def __init__(self):
        # read from immortatron.json
        # determine what next folder is -- random is fine
        #

        self.folder = 'deaths-13-kick-vs-self/'  # base?
        self.mode = None #'R' # 'R' #'R'  # 'R' # W:write,R:Read,None:none

        self.init_death_prob = 1.0
