REDIS = True

from pprint import pprint as pp
import redis
import pickle as pkl

global red
red = redis.StrictRedis(host='localhost', port=6379, db=0) #, charset="utf-8", decode_responses=True)

class redpom():
    pass

class redpom_q(redpom):

    def enq(self, queue_label, data={}):
        res = red.lpush( queue_label, pkl.dumps( data ) )
        return res

    def reenq(self, existing_queue_label, new_queue_label, count=1):
        res = red.brpoplpush( existing_queue_label, new_queue_label )
        return res

    def deq(self, queue_label, count=1):
        res = red.lpop( queue_label)
        if res is None:
            return None
        res_data = pkl.loads( res )
        return res_data

    def view(self, queue_label, count=1):
        res = red.lrange( queue_label, 0, -1)
        return res

    def clear(self, queue_label):
        res = red.ltrim( queue_label, 1, 0)
        return res




if 0:
    pp(red.set('foo', 'bar'))
    pp(red.get('foo'))

    # store stats dict by key
    user={'hey':43,'nice':True}
    red.hmset("pythonDict", user)

    d=red.hgetall("pythonDict")
    pp(d)
    pp(d['nice'])

