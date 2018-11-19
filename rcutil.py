import os
import random
import string



def get_file_list(folder):
    return os.listdir(folder)

def get_rand_file(folder):
    randfile = random.choice(os.listdir(folder))
    return randfile


def get_rand_string(len=16):
    ''' suitable for filename prefixes '''
    randhash = ''.join(random.choices(string.ascii_letters + string.digits, k=len))
    return randhash



import signal

def signal_install__int_default():
        print(' -- sigint: restoring default')
        signal.signal(signal.SIGINT, signal.default_int_handler)

def signal_install__int_null():
        print(' -- sigint: disabling')
        signal.signal(signal.SIGINT, sigint_handler_null)


def sigint_handler_null(signum, frame):
        print('Ignoring CTRL+C for now')
