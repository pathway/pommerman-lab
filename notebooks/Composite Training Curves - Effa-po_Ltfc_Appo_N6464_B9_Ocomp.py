
# coding: utf-8

# # Composite training curves

# - asd
# 

# In[2]:


get_ipython().magic(u'matplotlib inline')

import matplotlib
import numpy as np
import matplotlib.pyplot as plt


# In[3]:


import pandas as pd


# In[4]:


fn='../Effa-po_Ltfc_Appo_N6464_B9_Ocomp/Effa-po_Ltfc_Appo_N6464_B9_Ocomp.csv'


# In[5]:


df=pd.read_csv(fn)


# In[6]:


df.tail(3)


# In[7]:


df.plot()


# In[8]:



df['avg_reward'].plot()


# In[9]:


df_agents_08 = df[ df['avg_reward']>0.7999 ]


# In[10]:


df[ df['avg_reward']>0.6 ]['avg_reward'].plot()


# In[11]:


df[['avg_reward' >0.6 ]]  ['avg_reward'].plot()


# In[12]:


def get_subres_agent_ratio(df,ratio):
    return df[df['avg_reward'] >0.6 ]

def gen_addra(df,col,win):
    df[col+'_ra'+str(win)] =pd.rolling_mean( df[col], window=win)
    return df

def addras(df,col,win):
    for w in [50,500,1000,2000]:
        df=gen_addra(df,'avg_reward',w)

def subflds(df):
    ar_flds_all=[l for l in list(df)  if 'avg_reward' in l]
    ar_flds_ra=[l for l in list(df)  if 'avg_reward_ra' in l]
    return {'all':ar_flds_all,'ra':ar_flds_ra}

def plots(df):
    flds=subflds(df)
    
    #df[flds['all']].plot()
    #df[flds['ra']].plot()
    df[['avg_reward_ra500','avg_reward_ra1000','avg_reward_ra2000']].plot()
    df[['avg_reward_ra1000','avg_reward_ra2000']].plot()
    #df.set_index('eps')['comp_ratio'][:2000].plot()


def process_all(df):
    res={'all':df}
    for ratio in [0.0,0.6,0.8,1.0]:
        a=get_subres_agent_ratio(df,ratio)
        res[ratio]=a
    return res

res=process_all(df)

#for agent_types in res.keys():
#   print(agent_types)
#    plots(res[agent_types])




# In[13]:


plots(res['all'])


# In[14]:


ar_flds_all


# In[15]:


df[ar_flds_all].plot()


# In[16]:


df[ar_flds_ra].plot()


# In[17]:


df[['avg_reward_ra500','avg_reward_ra1000','avg_reward_ra2000']].plot()


# In[18]:


df.set_index('eps')['comp_ratio'][:5000].plot()


# In[43]:


pd.rolling_mean(df.set_index('eps')['comp_ratio'],1 ).plot()


# In[40]:


pd.rolling_mean(df.set_index('eps')['comp_ratio'],1000 ).plot()


# In[20]:


df['secs'].plot()


# In[21]:


df['secs'].plot(logy=True)


# In[61]:


df.plot(x='comp_ratio', y='avg_reward',  style='o', markersize=0.1)


# In[62]:


import numpy as np
import numpy.random
import matplotlib.pyplot as plt


heatmap, xedges, yedges = np.histogram2d(df['comp_ratio'], df['avg_reward'], bins=100)
extent = [xedges[0], xedges[-1], yedges[0], yedges[-1]]

plt.clf()
plt.figure(figsize=(10,10))
plt.imshow(heatmap.T, extent=extent, origin='lower')
plt.show()

