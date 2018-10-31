import redislib
from pprint import pprint as pp
import numpy
import stats_help
import pommerman.obs_transformer

def inspect_set(key):
    ss = redislib.redset(key)
    c = ss.scard()
    print(key, 'SET','cardinality:', c)

    res = ss.srandmember()
    print('========== Rand example ==========')
    stats_help._print_object_info(key, res)

def inspect_list(key):
    ss = redislib.redlist(key)
    c = ss.llen()
    print(key, 'LIST','cardinality:', c)

    res = ss.rand()
    print('========== Rand example ==========')
    stats_help._print_object_info(key, res)


rb = redislib.redbase()
kys = rb.keys()

import sys
if sys.argv[1]=='all':

    print(' ALL KEYS ')
    for kk in kys:
        obj_type = rb.typeof(kk)
        if obj_type=='set': inspect_set(kk)
        if obj_type=='list': inspect_list(kk)

if sys.argv[1]=='item':

    which_layers=[19] # step mod

    key = 'futron_storage_list'
    ss=redislib.redlist(key)
    start = -200
    end=start
    res=ss.lrange(start,end)
    stats_help._print_object_info(key,res)
    pommerman.obs_transformer._inspect_layered_obs(res[0][2],which_layers)

    ss=redislib.redlist(key)
    start = 200
    end=start
    res=ss.lrange(start,end)
    stats_help._print_object_info(key,res)
    pommerman.obs_transformer._inspect_layered_obs(res[0][2],which_layers)

    #which_layers=[17,18,19]

    print('OBS')
    pommerman.obs_transformer._inspect_layered_obs(res[0][2],which_layers)

    print('PASTRON NP')
    pommerman.obs_transformer._inspect_layered_obs(res[0][0],which_layers)

    print('PASTRON STACK')
    for idx,ar in enumerate(res[0][6]):
        pommerman.obs_transformer._inspect_layered_obs(ar, which_layers)

    print(' ### tumbler ')

    from pommerman import obs_transformer
    import numpy as np
    res_obs=res[0][2]
    res_obs=np.expand_dims(res_obs,axis=0)

    stats_help._print_object_info('res obs',res_obs )
    obs_transformer._inspect_layered_obs(res_obs,layer=0,dim=4,small=False)

    # marvel at this incantation
    tmblr=stats_help.np_tumbler_all_tensor2tensor(res_obs,axes=(1,2,),concat_axis=0,flip_axis=2)
    stats_help._print_object_info('tmblr', tmblr)

    for k in range(0,8):
        print('tmbl ',k)
        obs_transformer._inspect_layered_obs(tmblr[k],layer=0,dim=3,small=False)

else:
    print('all, item listname, ')