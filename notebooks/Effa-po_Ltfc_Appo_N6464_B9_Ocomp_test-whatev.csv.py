
# coding: utf-8

# # Composite training curves

# - asd
# 

# In[27]:


get_ipython().magic(u'matplotlib inline')

import matplotlib
import numpy as np
import matplotlib.pyplot as plt


# In[28]:


import pandas as pd


# In[47]:


fn='../Effa-po_Ltfc_Appo_N6464_B9_Ocomp_test-whatev/Effa-po_Ltfc_Appo_N6464_B9_Ocomp_test-whatev.csv'


# In[48]:


df_full=pd.read_csv(fn)


# In[49]:


df_full.tail(3)


# In[50]:


df_full.plot()


# In[61]:


df=df_full[90:]


# In[62]:


df.plot()


# In[63]:


df['loop'].plot()


# In[64]:


df['eps'].plot()


# In[65]:


df.plot(x='eps',y='avg_reward')


# In[76]:


def gen_addra(df,col,win):
    df[col+'_ra'+str(win)] =pd.rolling_mean( df[col], window=win, center=True)
    return df


# In[84]:


df2=df

for ra in [3,5,10,20,25]:
    df2=gen_addra(df2,'avg_reward',ra)
    df2.plot(x='eps',y='avg_reward_ra'+str(ra))


# In[66]:



df.plot(x='eps',y='secs',logy=True)


# In[67]:


df.plot(x='eps',y='avg_steps',logy=True)

