
# coding: utf-8

# # Composite training curves

# - asd
# 

# In[39]:


get_ipython().magic(u'matplotlib inline')

import matplotlib
import numpy as np
import matplotlib.pyplot as plt


# In[40]:


import pandas as pd


# In[41]:


fn='../Effa-po_Ltfc_Appo_N32_B9_Ocomp/Effa-po_Ltfc_Appo_N32_B9_Ocomp.csv'


# In[42]:


df=pd.read_csv(fn)


# In[58]:


df.tail(3)


# In[44]:


df.plot()


# In[45]:


df['avg_reward'].plot()


# In[64]:


df.set_index('eps')['comp_ratio'].plot()


# In[47]:


df['secs'].plot()


# In[48]:


df['secs'].plot(logy=True)


# In[49]:


df.plot(x='comp_ratio', y='avg_reward',  style='o', markersize=0.1)


# In[50]:


import numpy as np
import numpy.random
import matplotlib.pyplot as plt


heatmap, xedges, yedges = np.histogram2d(df['comp_ratio'], df['avg_reward'], bins=100)
extent = [xedges[0], xedges[-1], yedges[0], yedges[-1]]

plt.clf()
plt.figure(figsize=(10,10))
plt.imshow(heatmap.T, extent=extent, origin='lower')
plt.show()

