class scoreboard():

    @staticmethod
    def init():
        res = []
        for a in [0, 1, 2, 3]:
            res.append({'win': 0, 'lose': 0, 'tie': 0, 'config': None })
        return res

    @staticmethod
    def add(tot, res):
        for idx, row in enumerate(res):
            for k in row.keys():
                if k!='config':
                    tot[idx][k] += res[idx][k]
        return tot



