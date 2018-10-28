REDIS = True

from pprint import pprint as pp
import redis
import pickle

global red
red = redis.StrictRedis(host='localhost', port=6379, db=0, charset="utf-8" ) #, decode_responses=True)
    # charset="utf-8", decode_responses=True : this bits translate from binary to usable strings

pkl = pickle.dumps
unpkl = pickle.loads

# calling code should not worry about pickling/unpickling

class redbase(object):
    def __init__(self):
        pass

    def keys(self):
        res =  red.keys()
        res = [rr.decode('utf-8') for rr in res]
        return res

    def typeof(self,name):
        res =  red.type(name)
        return res.decode('utf-8')

    def ping(self):
        res = red.ping()
        return res


class redname(redbase):
    def __init__(self,name):
        super().__init__()
        self.name=name

    def delete(self):
        res =  red.delete(self.name)
        return res

    def exists(self):
        res =  red.exists(self.name)
        return res




class redset(redname):
    def __init__(self,name):
        super().__init__(name)

    def scard(self):
        res =  red.scard(self.name)
        return res

    def sadd(self,value):
        pv = pkl(value)
        res =  red.sadd(self.name, pv)
        return res

    def srandmember(self):
        res_all = self.srandbatch(1)
        if not res_all: return None
        return res_all[0]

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

import random

class redlist(redname):
    def __init__(self,name):
        super().__init__(name)

    def lpush(self,value):
        pv = pkl(value)
        res =  red.lpush(self.name, pv)
        return res

    def rand(self):
        if self.llen()==0:
            return None
        idx = random.randint(0, self.llen() )
        res = red.lindex(self.name,idx)
        if not res: return None
        res_dec = unpkl(res)
        return res_dec

    def lrange(self, start=0, count=0):
        res_all = red.lrange(self.name,start,count)
        res_ar=[]
        for mm in res_all:
            res_dec = unpkl(mm)
            #print(res_dec)
            res_ar.append(res_dec)
        return res_ar

    def llen(self):
        res = red.llen(self.name)
        return res

    # atomic move to another list
    def rpoplpush(self, dest_list_name):
        res = red.rpoplpush(self.name, dest_list_name)
        return res




class redpom_q(redname):
    def __init__(self, name):
        super().__init__(name)

    def enq(self, data={}):
        res = red.lpush( self.name, pkl( data ) )
        return res

    def reenq(self, new_queue_label, count=1):
        res = red.brpoplpush( self.name, new_queue_label )
        return res

    def deq(self, count=1):
        res = red.lpop( self.name )
        if res is None:
            return None
        res_data = unpkl( res )
        return res_data

    def view(self,  count=1):
        res = red.lrange( self.name, 0, -1)
        return res

    def clear(self ):
        res = red.ltrim( self.name, 1, 0)
        return res




if __name__=="__main__":
    pp(red.set('foo', 'bar'))
    pp(red.get('foo'))

    # store stats dict by key
    user={'hey':43,'nice':True}
    red.hmset("pythonDict", user)

    d=red.hgetall("pythonDict")
    pp(d)
    # notice the keys end up binary..
    pp(d[b'nice'])

