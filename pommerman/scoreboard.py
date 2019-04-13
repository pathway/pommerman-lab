def rndstr(ff):
    return "{0:.2f}".format(round(ff, 3))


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
                if k=='config':
                    tot[idx][k] = res[idx][k]
                else:
                    tot[idx][k] += res[idx][k]
        return tot

    @staticmethod
    def metrics(total_res):
        games=total_res[0]['win']+ total_res[0]['lose']+total_res[0]['tie']
        SCORE_WIN = 1.0
        SCORE_LOSE = -1.0
        SCORE_TIE = 0.0
        ratios=[]
        for idx, r in enumerate(total_res):
            score = r['win'] * SCORE_WIN + r['tie'] * SCORE_TIE + r['lose'] * SCORE_LOSE
            if games:
                ratio = score / games
                #if idx == 0: learn_agent_score = ratio
            else:
                ratio = 0.0
            ratios.append(ratio)
        return ratios,games


    @staticmethod
    def print(total_res):
        games=total_res[0]['win']+ total_res[0]['lose']+total_res[0]['tie']
        print("")
        print('#\t W\t T\t L\t games\t', games)
        SCORE_WIN = 1.0
        SCORE_LOSE = -1.0
        SCORE_TIE = 0.0
        for idx, r in enumerate(total_res):
            score = r['win'] * SCORE_WIN + r['tie'] * SCORE_TIE + r['lose'] * SCORE_LOSE

            if games:
                ratio = score / games
                #if idx == 0: learn_agent_score = ratio
            else:
                ratio = 0.0
            print(idx, '\t', r['win'], '\t', r['tie'], '\t', r['lose'], '\t', rndstr(score), rndstr(ratio),
                  '%20s' % r['config'])

            if games:
                print(idx, ' \t ', rndstr(r['win'] / games), '\t', rndstr(r['tie'] / games), '\t', rndstr(r['lose'] / games), )
