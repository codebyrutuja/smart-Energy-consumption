#!/usr/bin/env python
# coding: utf-8

# Smart Energy Consumption Predictor 

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# In[2]:


df = pd.read_csv("household_power_consumption.txt",sep=';')


# In[3]:


df.to_csv("household_power_consumption.csv",index=False)
print("txt data is converted to csv file ")


# Data cleaning
# 

# In[10]:


df.head()


# In[11]:


df.info()


# In[6]:


df.describe()


# In[12]:


# duplicates
df.duplicated()


# Data Preprocessing
# 

# In[13]:


from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error


# In[14]:


# checking missing values
df.isnull().sum()


# In[15]:


df["Date"] = df["Date"].astype(str)
df["Time"] = df["Time"].astype(str)



# In[16]:


df['Sub_metering_3']


# In[45]:


numeric_cols = df[['Global_active_power', 'Global_reactive_power', 'Voltage', 'Global_intensity',
         'Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3']]


# In[46]:


# Remove commas and convert to float
for col in df:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col].astype(str).str.replace(',', '.'), errors='coerce')


# In[47]:


df = df.dropna()


# In[48]:


#  Combine Date and Time if exists
if 'Date' in df.columns and 'Time' in df.columns:
    df['datetime'] = pd.to_datetime(df['Date'].astype(str) + ' ' + df['Time'].astype(str), dayfirst=True)
    df.set_index('datetime', inplace=True)

print(df.dtypes)
print(df.head())


# In[ ]:





# In[ ]:





# In[49]:


df.isnull().sum()


# Feature Engineering

# In[50]:


# lag features, you give your model past context to predict future values.
df['lag_1'] = df['Global_active_power'].shift(1)
df['lag_2'] = df['Global_active_power'].shift(2)
df['lag_3'] = df['Global_active_power'].shift(3)


# In[ ]:





# define features and target variable 

# In[51]:


features = ['lag_1', 'lag_2','lag_3', 'Global_reactive_power', 'Voltage',
            'Global_intensity', 'Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3']


# In[52]:


X = df[features]
y = df['Global_active_power']


# In[53]:


df.isnull().sum()


# In[54]:


df.dropna(inplace = True)


# In[55]:


df.isnull().sum()


# spliting into dataset

# In[56]:


X_train, X_test, y_train, y_test = train_test_split(X,y, test_size = 0.2,shuffle = False)


# Feature Scaling 

# In[57]:


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# Training Random Forest  Regressor model

# In[59]:


from sklearn.ensemble import RandomForestRegressor


# In[31]:


rfr = RandomForestRegressor(n_estimators=20,max_depth = 10, random_state=42)
rfr.fit(X_train_scaled, y_train)


# In[60]:


y_pred = rfr.predict(X_test)


# Evaluting random forest regressor

# In[61]:


from sklearn.metrics import mean_squared_error


rmse = mean_squared_error(y_test, y_pred, squared=False)
print(f"RMSE: {rmse:.3f} kW")


# Data Visulation for project
# 
# 

# In[62]:


# 1. Time Series Plot
plt.figure(figsize=(12,5))
plt.plot(df.index[:1000], df['Global_active_power'][:1000], color='blue')
plt.title('Global Active Power (First 1000 Records)')
plt.xlabel('Datetime')
plt.ylabel('Global Active Power (kW)')
plt.xticks(rotation=45)
plt.show()


# In[63]:


# 2. Histogram of Global Active Power
# -------------------------
plt.figure(figsize=(8,5))
plt.hist(df['Global_active_power'], bins=50, color='green', alpha=0.7)
plt.title('Histogram of Global Active Power')
plt.xlabel('Global Active Power (kW)')
plt.ylabel('Frequency')
plt.show()


# In[ ]:





# In[66]:


#  4. Sub-Metering Comparison
# -------------------------
plt.figure(figsize=(12,5))
plt.plot(df.index[:1000], df['Sub_metering_1'][:1000], label='Sub_metering_1')
plt.plot(df.index[:1000], df['Sub_metering_2'][:1000], label='Sub_metering_2')
plt.plot(df.index[:1000], df['Sub_metering_3'][:1000], label='Sub_metering_3')
plt.title('Sub Metering Comparison (First 1000 Records)')
plt.xlabel('Datetime')
plt.ylabel('Energy sub metering (Wh)')
plt.legend()
plt.xticks(rotation=45)
plt.show()


# In[40]:


df.info()


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:




