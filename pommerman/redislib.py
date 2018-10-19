REDIS = True

from pprint import pprint as pp
import redis
import pickle

global red
red = redis.StrictRedis(host='localhost', port=6379, db=0) #, charset="utf-8", decode_responses=True)

pkl = pickle.dumps
unpkl = pickle.loads

# calling code should not worry about pickling/unpickling

class redset():
    def __init__(self,name):
        self.name=name

    def sadd(self,value):
        pv = pkl(value)
        res =  red.sadd(self.name, pv)
        return res

    def srandbatch(self,count):
        res_all = red.srandmember(self.name,count)
        res_ar=[]
        for mm in res_all:
            res_dec = unpkl(mm)
            #print(res_dec)
            res_ar.append(res_dec)
        return res_ar

    def smembers(self):
        m= red.smembers(self.name)
        return [unpkl(mm) for mm in m]


class redpom():
    pass

class redpom_q(redpom):

    def enq(self, queue_label, data={}):
        res = red.lpush( queue_label, pkl( data ) )
        return res

    def reenq(self, existing_queue_label, new_queue_label, count=1):
        res = red.brpoplpush( existing_queue_label, new_queue_label )
        return res

    def deq(self, queue_label, count=1):
        res = red.lpop( queue_label)
        if res is None:
            return None
        res_data = unpkl( res )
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

