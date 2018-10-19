import numpy as np

try:
    from . import redislib
except: pass

try:
    import redislib
except: pass


import copy


def obs_arraystack_fuse(stack):
    #return np.concatenate(stack, axis=1)
    if len(stack[0].shape)==4:
        return np.concatenate(stack, axis=3)
    if len(stack[0].shape)==3:
        return np.concatenate(stack, axis=2)


def obs_npstack_fuse(stack):
    #return np.concatenate(stack, axis=1)
    if len(stack.shape)==4:
        return np.concatenate(stack, axis=3)
    elif len(stack.shape)==3:
        return np.concatenate(stack, axis=2)
    return None

def futron_input_layers(obs):
    #obs = np.transpose(obs,axes=(0,3,1,2))
    return obs[:,:,:].astype(float)

def futron_label_layers(obs):
    #obs = np.transpose(obs,axes=(0,3,1,2))
    return obs[:,:,:].astype(float)


'''

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms


def trainer():
    # Hyper-parameters
    input_size = 784
    num_classes = 10
    num_epochs = 100
    batch_size = 128
    learning_rate = 0.001

    #device_label='cpu'
    device_label='cuda'
    device = torch.device(device_label)  #

    kwargs = {'num_workers': 1, 'pin_memory': True}  #if use_cuda else {}


    # MNIST dataset (images and labels)
    train_dataset = torchvision.datasets.MNIST(root='../../data',
                                               train=True,
                                               transform=transforms.ToTensor(),
                                               download=True)

    test_dataset = torchvision.datasets.MNIST(root='../../data',
                                              train=False,
                                              transform=transforms.ToTensor())

    # Data loader (input pipeline)
    train_loader = torch.utils.data.DataLoader(dataset=train_dataset,
                                               batch_size=batch_size,
                                               shuffle=True,  **kwargs)

    test_loader = torch.utils.data.DataLoader(dataset=test_dataset,
                                              batch_size=batch_size,
                                              shuffle=False,  **kwargs)


    # Logistic regression model
    model = nn.Linear(input_size, num_classes)
    model = model.to(device=device)

    # Loss and optimizer
    # nn.CrossEntropyLoss() computes softmax internally
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

    # Train the model
    total_step = len(train_loader)
    for epoch in range(num_epochs):
        for i, (images, labels) in enumerate(train_loader):
            images = images.to(device=device)
            labels = labels.to(device=device)

            # Reshape images to (batch_size, input_size)
            images = images.reshape(-1, 28 * 28)

            # Forward pass
            outputs = model(images)
            #outputs = outputs.cuda()
            loss = criterion(outputs, labels)

            # Backward and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if (i + 1) % 100 == 0:
                print('Epoch [{}/{}], Step [{}/{}], Loss: {:.4f}'
                      .format(epoch + 1, num_epochs, i + 1, total_step, loss.item()))

    # Test the model
    # In test phase, we don't need to compute gradients (for memory efficiency)
    with torch.no_grad():
        correct = 0
        total = 0
        for images, labels in test_loader:
            images = images.reshape(-1, 28 * 28)
            outputs = model(images)
            #outputs.to(device=device)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum()

        print('Accuracy of the model on the 10000 test images: {} %'.format(100 * correct / total))

    # Save the model checkpoint
    torch.save(model.state_dict(), 'model.ckpt')








class FutronNet(nn.Module):

    def __init__(self):
        super().__init__()

        inchan=28   # pastron_stack + obs

        chan=64
        self.conv1 = nn.Conv2d(inchan, chan, kernel_size=5, stride=2)
        self.bn1 = nn.BatchNorm2d(chan)

        chan2 = 64
        self.conv2 = nn.Conv2d(chan, chan2, kernel_size=5, stride=2)
        self.bn2 = nn.BatchNorm2d(chan2)

        out_chan = 42
        self.conv3 = nn.Conv2d(chan2, out_chan, kernel_size=5, stride=2)


    def forward(self, x):
        x = self.conv1(x)
        return x

        x = x.type(torch.FloatTensor)
        return x

        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.conv3(x)
        return x.view(x.size(0), -1)



def train2(train_pairs):
    device_label='cpu'
    device = torch.device(device_label)  #

    num_epochs = 2

    # Hyper-parameters
    input_size = 784
    num_classes = 10
    batch_size = 128
    learning_rate = 0.001

    # Logistic regression model
    model = FutronNet()
    model = model.to(device=device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

    total_step = 10
    for epoch in range(num_epochs):
        for i, (inputs, labels) in enumerate(train_pairs):

            inputs = [futron_input_layers(ii) for ii in inputs]
            #inputs = [np.transpose(ii,(0, 3, 2, 1)) for ii in inputs]

            inputs = obs_npstack_fuse(inputs)
            inputs = torch.tensor(inputs)
            inputs = inputs.float()
            inputs = inputs.to(device=device)

            label = futron_label_layers(labels)
            labels = torch.tensor(labels)
            labels = labels.float()
            labels = labels.to(device=device)

            # Reshape images to (batch_size, input_size)
            #inputs = inputs.reshape(-1, 28 * 28)

            # Forward pass
            model_output = model(inputs)
            model_output = model_output.float()
            #outputs = outputs.cuda()
            loss = criterion(model_output, labels)

            # Backward and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if (i + 1) % 100 == 0:
                print('Epoch [{}/{}], Step [{}/{}], Loss: {:.4f}'
                      .format(epoch + 1, num_epochs, i + 1, total_step, loss.item()))

    # Test the model
    # In test phase, we don't need to compute gradients (for memory efficiency)
    ' ''
    with torch.no_grad():
        correct = 0
        total = 0
        for images, labels in test_loader:
            images = images.reshape(-1, 28 * 28)
            outputs = model(images)
            #outputs.to(device=device)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum()

        print('Accuracy of the model on the 10000 test images: {} %'.format(100 * correct / total))

    # Save the model checkpoint
    torch.save(model.state_dict(), 'model.ckpt')
    ' ''

'''




'''Trains a simple convnet on the MNIST dataset.
Gets to 99.25% test accuracy after 12 epochs
(there is still a lot of margin for parameter tuning).
16 seconds per epoch on a GRID K520 GPU.
'''

import keras
from keras.datasets import mnist
from keras.models import Sequential
from keras.layers import Dense, Dropout, Flatten
from keras.layers import Conv2D, MaxPooling2D
from keras import backend as K
import tensorflow as tf


#k=K.tensorflow_backend._get_available_gpus()
#print(k)

FUTRON_LAYERS_OUT=4

class deep_net_keras:

    filepath='model_saved.save'
    batch_size=128

    def __init__(self,filepath):
        self.setpath(filepath)

    def setpath(self,filepath):
        self.filepath = filepath

    def load(self):
        try:
            self.model = keras.models.load_model(self.filepath)
            print('Load keras model: OK')
            return self.model
        except:
            print('Load keras model: FAIL')
            return None

    def save(self):
        self.model.save(self.filepath)

    def load_or_init(self):
        if not self.load():
            self.create_model()
            self.compile()

    def create_model(self):
        self._create_model( self.input_shape)

    def _create_model(self, input_shape):
        inputs = keras.Input(shape=input_shape)

        x=Conv2D(32, kernel_size=(5, 5),
                         activation='relu',padding='same',)(inputs)
        x=keras.layers.BatchNormalization()(x)
        x=Conv2D(32, kernel_size=(5, 5),activation='relu',padding='same',)(x)
        x=keras.layers.BatchNormalization()(x)
        x=Conv2D(32, kernel_size=(5, 5),activation='relu',padding='same',)(x)
        x=keras.layers.BatchNormalization()(x)
        x=Conv2D(32, kernel_size=(5, 5),activation='relu',padding='same',)(x)
        x=keras.layers.BatchNormalization()(x)
        x=Conv2D(32, kernel_size=(5, 5),activation='relu',padding='same',)(x)
        x=keras.layers.BatchNormalization()(x)
        x=Conv2D(FUTRON_LAYERS_OUT, kernel_size=(5, 5), activation='linear', padding='same', )(x)
        predictions=x

        #predictions=keras.layers.add( [x,inputs])

        self.model = keras.Model( inputs=inputs, outputs=predictions)
        return self.model


    def compile(self):
        loss=keras.losses.mean_squared_error
            #categorical_crossentropy
        self.model.compile(loss=loss,
                  optimizer=keras.optimizers.Adam(), #keras.optimizers.Adadelta(),
                  metrics=['accuracy'])

    def fit(self,x_train, y_train,x_test, y_test):
        batch_size = self.batch_size
        epochs=5
        self.model.fit(x_train, y_train,
                  batch_size=batch_size,
                  epochs=epochs,
                  verbose=1,
                  validation_data=(x_test, y_test))

    def eval(self, x_test, y_test):
        score = self.model.evaluate(x_test, y_test, verbose=0)
        print('Test loss:', score[0])
        print('Test accuracy:', score[1])
        return score[1]

import sklearn
import sklearn.model_selection









class Futron:
    memory = []
    example_obs = None

    def __init__(self):
        self.count = 0
        self.load()
        self.storage = redislib.redset('futron_storage')


    def store(self, past_obs, action, obs, reward, done ):
        self.example_obs=obs    # isnt right
        tupl = (past_obs, action, obs, reward, done)
        #self.memory.append( tupl )
        self.storage.sadd( tupl )
        self.count += 1
        SAVE_FREQ = 1000
        if self.count % SAVE_FREQ == 0:
            self.save()
        pass

    def save(self):
        # cloudpkl?
        # torch.save(model.state_dict(), PATH)
        pass

    def load(self):
        # cloudpkl?
        pass

    # convert from (regular python) arrays, to numpy arrays
    def mems_to_stack(self,mems):
        x = []
        y = []
        for m in mems:

            # input vector
            x.append(np.concatenate(m[0], axis=3))

            # output vector
            outs=[]
            for out in m[1]:
                outs.append( out[:,:,8:12] ) # flames, bombs, bomb_blast_strength, bomb_life
            y_fused = np.concatenate(outs, axis=1)
            #y_fused = np.expand_dims(y_fused, axis=2)
            y.append(np.expand_dims(y_fused, 0))

        x_stack = np.concatenate(x, axis=0)
        y_stack = np.concatenate(y, axis=0)
        return x_stack, y_stack


    def fetch_batch(self):
        # fetch samples
        batch_size=1024*4
        mems = self.sample(batch_size)
        if mems==[]: print("no memories"); return
        mems_stack_in, mems_stack_out  = self.mems_to_stack(mems)
        print( mems_stack_in.shape, mems_stack_out.shape)
        return mems_stack_in, mems_stack_out


    def train_step(self):
        import numpy
        import random

        x_all, y_all = self.fetch_batch()
        self.model = deep_net_keras('model_saved1.keras')
        self.model.input_shape = (x_all.shape[1], x_all.shape[2], x_all.shape[3],)

        self.model.load_or_init()
        print(self.model.model.summary())

        print("TRAINUP")
        for iter in range(0,20):
            print ('*** Itern ',iter)
            x_all, y_all = self.fetch_batch()
            x_train, x_test, y_train, y_test = sklearn.model_selection.train_test_split(x_all, y_all)
            # kn.create_model()
            # kn.compile()
            self.model.fit(x_train, y_train, x_test, y_test)
            self.model.eval(x_test, y_test)

        print("SAVING")
        self.model.save()

        z=None
        tries=0
        while z is None:
            ind = random.randint(0, len(x_test)-1)
            if np.sum( y_test[ind] ) or tries>10:
                z = numpy.expand_dims(x_test[ind], 0)
                zy = numpy.expand_dims(y_test[ind], 0)
            tries+=1

        layer = 0
        row = 9
        # print("z")
        # z[layer][row][3]=0.654321
        # print(z[layer][row])

        # output probs
        print("predict")
        ypred = self.model.model.predict(z)
        print("ypred")
        print(ypred)  # [layer][row])

        row_labels = ['Fog', 'SELF', 'ENEMY', 'ALLY',
                      'Wood', 'Rigid', 'Kick', 'ExtraBomb',
                      'Flames', 'Bomb',
                      'bomb_blast_strength', 'bomb_life', 'AUX']

        for row in range(0,FUTRON_LAYERS_OUT): #range(0, 13):
            print('----------------------------')
            np.set_printoptions(precision=2)

            print(" ROW :", row_labels[row+8])
            print("Raw predicted")
            with np.printoptions(precision=2, suppress=True):
                print(ypred[ 0, :, :, row])
                print("Round predicted")
                print(np.round(ypred[ 0, :, :, row]))
                print("Actual")
                print(zy[ 0, :, :, row])  # [layer][row])



        # train model
        # self.model

        self.save()

    def sample(self, batch_size):
        rb= self.storage.srandbatch(batch_size)
        res = [(rec[0],rec[2]) for rec in rb]
        return res

    def load_model(self):
        #model = TheModelClass(*args, **kwargs)
        #model.load_state_dict(torch.load(PATH))
        #model.eval()
        pass

    def predict(self, obs):
        return self.example_obs





class Rememberator():
    _permamem = None

    def __init__(self, obs):
        self.reset(obs)

    def reset(self,obs):
        self._permamem = np.zeros_like(obs)

    def get(self):
        return self._permamem

    def store(self, obs):
        self._permamem = obs # NOT RIGHT
        pass

    def tick(self):
        #move state fwd 1 step so memories can age
        pass




HISTRON = True
HIST_LEN = 2
REMEMBERATOR = True
FUTRON = True
FUTRON_PREDICT = False

class Memtron():
    example_obs = None
    pastron_stack = None   # Pastron stack

    def __init__(self,example_obs):
        if HISTRON:
            self.pastron_stack = [np.zeros_like(example_obs) for i in range(0, HIST_LEN)]
        if REMEMBERATOR:
            self.rememberator = Rememberator(example_obs)
        if FUTRON:
            self.futron = Futron()
        self.example_obs=example_obs


    def memerate(self, obs):
        if REMEMBERATOR:
            # self._fullboard_permamem.remember(obs)  #
            # at first: just add the rigids.
            self.rememberator.store(obs)

        stack = []

        # add to recent memory stack
        if HISTRON:
            _prev_last_obs = copy.deepcopy(self.pastron_stack)
            self.pastron_stack.append(obs)
            self.pastron_stack.pop(0)

            stack.append( obs_arraystack_fuse(self.pastron_stack))
        else:
            stack.append(self.obs)

        if REMEMBERATOR:
            stack.append(self.rememberator.get())

        if FUTRON and FUTRON_PREDICT:
            # futron inputs: rememberator
            futron_stacked_obs = obs_npstack_fuse(stack)
            future = self.futron.predict(futron_stacked_obs)
            stack.append(future)


        stacked_obs = obs_arraystack_fuse(stack)
        return stacked_obs, _prev_last_obs


    def episode_reset(self):
        if HISTRON:
            self._last_obs = [np.zeros_like(self.example_obs) for i in range(0, HIST_LEN)]

        if REMEMBERATOR:
            self.rememberator.reset(self.example_obs)

        if FUTRON:
            sample = self.futron.sample(1)


    def remember_transition(self,prev_obs,action,obs,r,done):
        if FUTRON:
            self.futron.store(prev_obs, action, obs, r, done)

        #   could do multistep prediction
        # actionreward_time_machine = train_predictor(action, self._prev_last_obs -> obs, reward)





import sys

if __name__ == "__main__":
    print("MAIN")
    futron = Futron()

    # this is silly
    futron.train_step()
