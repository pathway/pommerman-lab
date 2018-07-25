
# coding: utf-8

# In[7]:


get_ipython().magic(u'matplotlib inline')

import matplotlib
import numpy as np
import matplotlib.pyplot as plt


# In[8]:


import pandas as pd


# In[2]:


fn='../Effa-po_Ltfc_Appo_N32_B9_Ocomp/Effa-po_Ltfc_Appo_N32_B9_Ocomp.csv'


# In[4]:


df=pd.read_csv(fn)


# In[5]:


df.head(3)


# In[12]:


df.plot()


# In[10]:


df['avg_reward'].plot()


# In[13]:


df['comp_ratio'].plot()


# In[31]:


df['secs'].plot()


# In[18]:


df.plot(x='comp_ratio', y='avg_reward',  style='o', markersize=0.1)


# In[34]:


import numpy as np
import numpy.random
import matplotlib.pyplot as plt


heatmap, xedges, yedges = np.histogram2d(df['comp_ratio'], df['avg_reward'], bins=100)
extent = [xedges[0], xedges[-1], yedges[0], yedges[-1]]

plt.clf()
plt.figure(figsize=(10,10))
plt.imshow(heatmap.T, extent=extent, origin='lower')
plt.show()

