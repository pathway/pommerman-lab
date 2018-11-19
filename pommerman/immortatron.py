
class Immortatron():
    def __init__(self):
        # read from immortatron.json
        # determine what next folder is -- random is fine
        #

        self.folders_past = ['deaths-14-start-vs-simple/',]  # base?
        self.folder = 'deaths-15-start-vs-simple/'  # base?

        #self.folders_past = ['deaths-14-start-vs-simple/',]  # base?

        self.mode = None #'R' #'R' #'R' # 'R' #'R'  # 'R' # W:write,R:Read,None:none
        self.mode = None #'R' #'R' #'R' # 'R' #'R'  # 'R' # W:write,R:Read,None:none

        self.init_death_prob = 1.0

    '''
    def eval(self,mode='NORM'):
        if mode=='NORM':
            # run multi_eval for limited loop
            # stop it when there are enough deaths
            pass

        if mode=='DEATHS':
            # run multi_eval for limited loop
        return ffa_score, team_score

    def phase_normal(self):

        self.set_state('NORM')
        self._set_folder()
        self.mode='W'

        norm_score1=self.eval('NORM')   # std.
        self.train()
        norm_score2=self.eval('NORM')   #
        # until we have a certain number of deaths

    def phase_redeath(self):

        self.mode='R'
        death_score1=self.eval('DEATHS')   #
        self.train()
        death_score2=self.eval('DEATHS')   #

    def phase(self):
        # how is phase set?

    '''

