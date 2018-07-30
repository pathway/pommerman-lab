
# coding: utf-8

# #  training curves

# - limited vis: WrappedAgent viewsize = 3
# - no layer separation
# - PPO, 64*64
# - partway thru, I changed the loop to rotate which agent is the learning agent.  That might affect training.

# In[250]:


get_ipython().magic(u'matplotlib inline')

import matplotlib
import numpy as np
import matplotlib.pyplot as plt


# In[251]:


import pandas as pd


# In[252]:


fn='../Effa-po_Ltfc_Appo_N6464_B9_Ocomp_test-whatev/Effa-po_Ltfc_Appo_N6464_B9_Ocomp_test-whatev.csv'


# In[253]:


df_full=pd.read_csv(fn)


# In[254]:


df_full.tail(3)


# In[255]:


df_full.plot()


# In[256]:


df=df_full[90:]


# In[257]:


df.plot()


# In[258]:


df.plot(x='eps',y='avg_reward')


# In[259]:


def gen_addra(df,col,win):
    df[col+'_ra'+str(win)] =df[col].rolling(window=win, center=True).mean()
    return df

def gen_ewm(df,col,com):
    df[col+'_ewm'+str(com)] =df[col].ewm(com=com).mean()
    return df



# In[260]:


ra_sizes=[1,5,10,20,50,75]
com_sizes=[0.1,10,100,1000,5000]


# In[261]:


df2=df

for ra in ra_sizes:
    df2=gen_addra(df2,'avg_reward',ra)
    df2.plot(x='eps',y='avg_reward_ra'+str(ra))

for com in com_sizes:
    df2=gen_ewm(df2,'avg_reward',com)    
    print(list(df2))
    df2.plot(x='eps',y='avg_reward_ewm'+str(com))


# In[262]:


df.plot(x='eps',y='secs')


# In[263]:


df2=df

for ra in ra_sizes:
    df2=gen_addra(df2,'secs',ra)
    df2.plot(x='eps',y='secs_ra'+str(ra))


# In[264]:


for com in com_sizes:
    df2=gen_ewm(df2,'secs',com)    
    print(list(df2))
    df2.plot(x='eps',y='secs'+str(com))


# In[ ]:


df.plot(x='eps',y='avg_steps',logy=True)


# In[ ]:


df2=df

for ra in ra_sizes:
    df2=gen_addra(df2,'avg_steps',ra)
    df2.plot(x='eps',y='avg_steps_ra'+str(ra))

