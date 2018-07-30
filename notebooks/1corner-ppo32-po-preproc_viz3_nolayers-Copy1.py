
# coding: utf-8

# #  training curves

# - limited vis: WrappedAgent viewsize = 3
# - no layer separation
# - PPO, 32 single layer
# - only board input
# - no layer separation

# In[1]:


get_ipython().magic(u'matplotlib inline')

import matplotlib
import numpy as np
import matplotlib.pyplot as plt


# In[2]:


import pandas as pd


# In[3]:


fn='../1corner-ppo32-po-preproc_viz3_nolayers/1corner-ppo32-po-preproc_viz3_nolayers.csv'


# In[4]:


df_full=pd.read_csv(fn)


# In[5]:


df_full.tail(3)


# In[6]:


df_full


# In[7]:


df_full.plot()


# In[8]:


df=df_full[72:]


# In[9]:


df.plot()


# In[10]:


df.plot(x='eps',y='avg_reward')


# In[11]:


def gen_addra(df,col,win):
    df[col+'_ra'+str(win)] =df[col].rolling(window=win, center=True).mean()
    return df

def gen_ewm(df,col,com):
    df[col+'_ewm'+str(com)] =df[col].ewm(com=com).mean()
    return df



# In[12]:


ra_sizes=[1,5,10,20,50,75]
com_sizes=[0.1,10,100,1000,5000]


# In[13]:


df2=df

for ra in ra_sizes:
    df2=gen_addra(df2,'avg_reward',ra)
    df2.plot(x='eps',y='avg_reward_ra'+str(ra))

for com in com_sizes:
    df2=gen_ewm(df2,'avg_reward',com)    
    df2.plot(x='eps',y='avg_reward_ewm'+str(com))


# In[14]:


df.plot(x='eps',y='secs')


# In[15]:


df2=df

for ra in ra_sizes:
    df2=gen_addra(df2,'secs',ra)
    df2.plot(x='eps',y='secs_ra'+str(ra))


# In[16]:


for com in com_sizes:
    df2=gen_ewm(df2,'secs',com)    
    print(list(df2))
    df2.plot(x='eps',y='secs_ewm'+str(com))


# In[17]:


df.plot(x='eps',y='avg_steps',logy=True)


# In[18]:


df2=df

for ra in ra_sizes:
    df2=gen_addra(df2,'avg_steps',ra)
    df2.plot(x='eps',y='avg_steps_ra'+str(ra))

