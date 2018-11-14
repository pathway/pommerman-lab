import numpy as np

indent='    '


def coordconv(source_shape_ar):
    xx = np.full_like(source_shape_ar, dtype=np.float32, fill_value=0.0)  # 0 to 10
    for ii in range(xx.shape[0]):
        for jj in range(xx.shape[0]):
            xx[ii, jj] = jj / 10.0  # full_obs['position'][0]/10.0

    yy = np.full_like(source_shape_ar, dtype=np.float32, fill_value=0.0)  # 0 to 10
    for ii in range(yy.shape[0]):
        for jj in range(yy.shape[0]):
            yy[ii, jj] = ii / 10.  # full_obs['position'][1] / 10.0

    #print(xx)
    #print(yy)
    return xx, yy


def _print_object_info(name,obj):
    if type(obj) == np.ndarray:
        print(name, 'numpy', obj.shape)
    elif type(obj) == tuple:
        print(name, 'tuple', len(obj))
        mx = min(len(obj),10)
        for i in range(0,mx):
            _print_object_info(indent+name + '[ '+str(i)+' ]', obj[i])
    elif type(obj) == list:
        print(name, 'list', len(obj) )
        mx = min(len(obj),10)
        for i in range(0,mx):
            _print_object_info(indent+name + '[ '+str(i)+' ]', obj[i])
    elif type(obj) == dict:
        print(name, 'dict', len(obj))
        mx = min(len(obj), 10)
        for i in obj.keys():
            _print_object_info(indent + name + '[ ' + str(i) + ' ]',obj[i] )
    else:
        print(name, type(obj), obj)


def softmax(x):
    """Compute softmax values for each sets of scores in x."""
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()


def weighted_choice(choices, weights, rand=True):
    weightsum = sum(weights)
    weights_rel = np.array(weights)/ weightsum

    #weights=softmax(weights)
    if not rand: # choose deterministically most likely (MLE)
        index_max = np.argmax(weights_rel)
        return choices[index_max]

    val = np.random.choice(choices, p=weights_rel)
    #print(weights)
    #print(choices)
    #print(val)
    return val





import random
def np_tumbler(input,tmbl, axes=(0,1,),flip_axis=0 ):
    tmbl = tmbl % 8
    if tmbl == 0:
        pass
    elif tmbl >= 4:
        # reflect
        input = np.flip(input, axis=flip_axis)
        tmbl -= 4

    if tmbl > 0:
        input = np.rot90(input, k=-tmbl, axes=axes)
    return input

def np_tumbler_random(input):
    tmbl = random.randint(0, 8)
    return np_tumbler(input,tmbl)

def np_tumbler_all_tensor2tensor(tens_in, axes=(0,1,), flip_axis=1, concat_axis=0):
    res = [np_tumbler(tens_in,tmbl,axes=axes,flip_axis=flip_axis) for tmbl in range(0, 8)]
    _print_object_info('np_tumbler_all_tensor2tensor res',res)
    return np.concatenate( res, axis=concat_axis)

def np_tumbler_all_single2array(input):
    res = [np_tumbler(input,tmbl) for tmbl in range(0, 8)]
    return res

def np_tumbler_all_array2array(input_array):
    full_new=[]
    for row in input_array:
        # array of 8 tumbles of this single row
        res = [np_tumbler(row, tmbl) for tmbl in range(0, 8)]
        full_new += res

    full_new += input_array
    return full_new


def np_tumbler_all_uniq(input):
    res=[]
    for tmbl in range(0, 8):
        nw = np_tumbler(input,tmbl)
        exists = False
        print('res:',res)
        print('nw:',res)
        for i in res:
            print('res_i:', i)
            if i==nw: exists=True
        if not exists: res.append(nw)
    return res




# if using vecenvs for parts of the stack, some parts can be 3D and some 4D
def obs_arraystack_fuse(stack):
    #return np.concatenate(stack, axis=1)
    dim=3
    if dim==4:
        dim4_stack=[ layer if len(layer.shape)==4 else np.expand_dims(layer,axis=0) for layer in stack ]
        return np.concatenate(dim4_stack, axis=3)
    else:
        dim3_stack=[ layer if len(layer.shape)==3 else np.squeeze(layer,axis=0) for layer in stack ]
        return np.concatenate(dim3_stack, axis=2)

    '''
    if len(stack[0].shape)==4:
        return np.concatenate(stack, axis=3)
    if len(stack[0].shape)==3:
        return np.concatenate(stack, axis=2)
    '''

def obs_npstack_fuse(stack):
    #return np.concatenate(stack, axis=1)
    if len(stack.shape)==4:
        return np.concatenate(stack, axis=3)
    elif len(stack.shape)==3:
        return np.concatenate(stack, axis=2)
    return None
