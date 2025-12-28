#!/usr/bin/env python
# coding: utf-8

# In[1]:


# ### Chương trình 2 trên 3
# ### Mục đích: Mã này thực hiện phân tích nhân tố và chọn lọc đặc trưng
# ### Đầu vào: bộ dữ liệu hàng tuần cuối cùng
# ### Đầu ra: Các yếu tố và đặc trưng rủi ro thanh khoản đã chọn 

# #### Cài đặt thư viện


# In[2]:


#get_ipython().system('pip install --upgrade xlrd')


# In[3]:


#get_ipython().system('pip install sklearn')


# In[4]:


#get_ipython().system('pip install scikit-learn')


# #### Nhập thư viện


# In[5]:


#nhập thư viện cục bộ
#thư viện sơ bộ
import preparation
from preparation import install_missing_packages
install_missing_packages()
import sys
import pandas as pd
import numpy as np
import seaborn as sns
from datetime import date
import warnings
#cấu hình các tệp dữ liệu
import config_unix_filesystem as config
from config_unix_filesystem import check_model_results_file
from config_unix_filesystem import check_if_exist_or_create_folders
from config_unix_filesystem import check_data_files_II
from sklearn.ensemble import RandomForestClassifier
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


try:
    import google.colab
    IN_COLAB = True
except:
    IN_COLAB = False

if IN_COLAB==True:    
    from google.colab import drive
    drive.mount('/content/gdrive/', force_remount=True)
    sys.path.append(config.path_to_module)


# In[6]:


# #### kiểm tra cấu hình và bộ dữ liệu


# In[7]:


check_data_files_II()
check_if_exist_or_create_folders()
check_model_results_file()


# #### Tải dữ liệu từ tệp


# In[8]:


df_new = pd.read_csv(config.weekly_dataset, parse_dates=["REPORTINGDATE"])
unnamedCols2 = [col for col in df_new.columns if 'Unnamed' in str(col)]
df_new.drop(columns=unnamedCols2, inplace=True)

dataset = pd.read_csv(config.dataWbook) #, sheet_name="finalDataset_240622", header=1)
unnamedCols = [col for col in dataset.columns if 'Unnamed' in col]
dataset.drop(columns=unnamedCols, inplace=True)
dataset.shape 


# In[9]:


# dfX_monthly.shape 


# #### Khám phá bộ dữ liệu


# In[10]:


df_new.head()


# In[11]:


#Số hàng và cột dữ liệu
sno_val = df_new.shape
sno_val


# In[12]:


#tên các cột
df_new.columns


# #### Tính toán các biến phái sinh


# In[13]:


df_new['CORE_DEPOSITS']=df_new.apply(lambda x: x['01_CURR_ACC']+x['03_SAVINGS']+x['04_OTHER_DEPOSITS'], axis=1)
df_new['TOTAL_DEPOSITS']=df_new.apply(lambda x: x['05_BANKS_DEPOSITS']+x['XX_CUSTOMER_DEPOSITS'], axis=1)
df_new['GL_TO_TOTAL_FUNDING']=df_new.apply(lambda x: x['EWAQ_GrossLoans']/(x['F125_LIAB_TOTAL']+0.0001), axis=1)
df_new['CD_TO_TOTAL_FUNDING']=df_new.apply(lambda x: x['CORE_DEPOSITS']/(x['F125_LIAB_TOTAL']+0.0001), axis=1)
df_new['CD_TO_TOTAL_ASSET']=df_new.apply(lambda x: x['CORE_DEPOSITS']/(x['F077_ASSETS_TOTAL']+0.0001), axis=1)
df_new['CD_TO_TOTAL_DEPOSIT']=df_new.apply(lambda x: x['CORE_DEPOSITS']/(x['TOTAL_DEPOSITS']+0.0001), axis=1)
df_new['LiqAsset2DemandLiab']=df_new.apply(lambda x: x['XX_TOTAL_LIQUID_ASSET']/(x['CORE_DEPOSITS'] + x['02_TIME_DEPOSIT']+0.0001), axis=1)
df_new['ExcessShortTLiab2LongTAsset']=df_new.apply(lambda x: (x['CORE_DEPOSITS'] + x['02_TIME_DEPOSIT']-x['XX_TOTAL_LIQUID_ASSET'])/(x['F077_ASSETS_TOTAL'] - x['XX_TOTAL_LIQUID_ASSET']+0.0001), axis=1)
df_new['CD_TO_TOTAL_ASSET']=df_new.apply(lambda x: x['CORE_DEPOSITS']/(x['F077_ASSETS_TOTAL']+0.0001), axis=1)
df_new['GL_TO_TOTAL_DEPOSITS']=df_new.apply(lambda x: x['EWAQ_GrossLoans']/(x['CORE_DEPOSITS'] + x['02_TIME_DEPOSIT']+0.0001), axis=1)
df_new['LIQASSET2TOTALASSET']=df_new.apply(lambda x: x['XX_TOTAL_LIQUID_ASSET']/(x['F077_ASSETS_TOTAL'] +0.0001), axis=1)
df_new['BANKSIZE']= np.log10(df_new['F077_ASSETS_TOTAL'])
df_new['LOAN2DEPOSIT']= df_new.apply(lambda x: x['EWAQ_GrossLoans']/(x['CORE_DEPOSITS'] + x['02_TIME_DEPOSIT'] +0.0001), axis=1)
df_new['LIQASSET2DEPOSIT']= df_new.apply(lambda x: x['XX_TOTAL_LIQUID_ASSET']/(x['CORE_DEPOSITS'] + x['02_TIME_DEPOSIT']+0.0001), axis=1)
df_new['CURRENTRATIO']= df_new.apply(lambda x: x['XX_TOTAL_LIQUID_ASSET']/(x['XX_TOTAL_LIQUID_LIAB'] + 0.0001), axis=1)
df_new['LIQASSET2TOTALASSET']= df_new.apply(lambda x: x['XX_TOTAL_LIQUID_ASSET']/(x['F077_ASSETS_TOTAL'] + 0.0001), axis=1)
df_new['VOLATILEDEPOSITS2LIAB']= df_new.apply(lambda x: (x['XX_TOTAL_LIQUID_ASSET']-x['CORE_DEPOSITS'])/(x['F125_LIAB_TOTAL'] + 0.0001), axis=1)
df_new['LOAN2ASSETS']= df_new.apply(lambda x: x['EWAQ_GrossLoans']/(x['F077_ASSETS_TOTAL']+0.0001), axis=1)
df_new['DOMESTICDEPOSIT2ASSETS']= df_new.apply(lambda x: (x['TOTAL_DEPOSITS']-x['10_FOREIGN_DEPOSITS_AND_BORROWINGS'])/(x['F077_ASSETS_TOTAL']+0.0001), axis=1)
df_new['LOAN2COREDEPOSIT']= df_new.apply(lambda x: x['EWAQ_GrossLoans']/(x['CORE_DEPOSITS']+0.0001), axis=1)
df_new['NHNNBAL2TOTALDEPOSIT']= df_new.apply(lambda x: x['XX_NHNN_BALANCE']/(x['TOTAL_DEPOSITS']+0.0001), axis=1)



# In[14]:


#Khám phá bộ dữ liệu mới
df_new.head(5)


# #### Phân tích nhân tố sử dụng tương quan


# In[15]:


df_new


# In[16]:


df_new.iloc[:,2:]


# In[17]:


df_new.iloc[:,2:].select_dtypes(include=[np.number]).corr()


# In[18]:


df_new.shape


# In[19]:


df_factors_cor = df_new.iloc[:,2:].select_dtypes(include=[np.number]).corr()
df_factors_cor


# In[20]:


df_factors_cor.to_csv(config.factors_corr)


# In[21]:


#trực quan hóa tương quan của tất cả các biến cho tất cả các tổ chức
plt.figure(figsize=(30,30))
sns.heatmap(df_new.iloc[:,2:].select_dtypes(include=[np.number]).corr(),annot=True, vmin = 0.2, vmax=1, cmap="Greens", fmt='0.1', annot_kws={'size': 8})
plt.title('Tương quan đáng kể của tất cả các biến cho các NHTM tại Việt Nam', pad=20)
plt.xlabel('Các biến Rủi ro Thanh khoản')
plt.ylabel('Các biến Rủi ro Thanh khoản')
plt.plot()


# In[22]:


plt.figure(figsize=(30,30))
sample_bank = df_new['INSTITUTIONCODE'].unique()[0]
sns.heatmap(df_new.iloc[:,2:][df_new['INSTITUTIONCODE']==sample_bank].select_dtypes(include=[np.number]).corr(),annot=True, vmin = 0.2, vmax=1, cmap="Greens", fmt='0.1', annot_kws={'size': 8})
plt.title(f'Tương quan dương đáng kể của tất cả các biến cho Ngân hàng {sample_bank} tại Việt Nam', pad=20)
plt.xlabel('Các biến Rủi ro Thanh khoản')
plt.ylabel('Các biến Rủi ro Thanh khoản')
plt.plot()



# In[23]:


plt.figure(figsize=(40,40))
sns.heatmap(df_new.iloc[:,2:].select_dtypes(include=[np.number]).corr(),annot=True, vmin = -1, vmax=-0.2, cmap="Greens", fmt='0.1', annot_kws={'size': 8})
plt.title('Tương quan âm đáng kể của các biến cho các NHTM tại Việt Nam', pad=20)
plt.xlabel('Các biến Rủi ro Thanh khoản')
plt.ylabel('Các biến Rủi ro Thanh khoản')
plt.plot()


# **Phân tích cho các yếu tố được xác định trong tài liệu**


# In[24]:


df_new.columns


# In[25]:


df_factors = df_new[['CURRENTRATIO',
                         'LIQASSET2DEPOSIT',
                         'TOTAL_DEPOSITS',
                         'CORE_DEPOSITS',
                         'LOAN2DEPOSIT',
                         'VOLATILEDEPOSITS2LIAB',
                         'NHNNBAL2TOTALDEPOSIT',
                         'LOAN2COREDEPOSIT',
                         'DOMESTICDEPOSIT2ASSETS',
                         'BANKSIZE',
                         'GDP',
                         'INF',
                         'LOAN2ASSETS',
                         'EWAQ_NPL',
                         'EWAQ_NPLsNetOfProvisions',
                         'EWAQ_NPLsNetOfProvisions2CoreCapital',
                         'LR',
                         'CD_TO_TOTAL_ASSET',
                         'LIQASSET2TOTALASSET',
                         'ExcessShortTLiab2LongTAsset']]


# In[26]:


plt.figure(figsize=(20,10))
sns.heatmap(df_factors.select_dtypes(include=[np.number]).corr(method='spearman', min_periods=1),annot=True, vmin = -1, vmax=1, cmap="Greys", fmt='0.1', annot_kws={'size': 8})
plt.title('Phân tích Tương quan của Các yếu tố Rủi ro Thanh khoản')
plt.xlabel('Các yếu tố Rủi ro Thanh khoản')
plt.ylabel('Các yếu tố Rủi ro Thanh khoản')
plt.savefig(config.results_path + '/heatmap_big_banks_vn.png')
#plt.show()


# In[27]:


plt.figure(figsize=(20,10))
sns.heatmap(df_factors.select_dtypes(include=[np.number]).corr(method='spearman', min_periods=1),annot=True, vmin = -0.6, vmax=0.6, cmap="Greys", fmt='0.1', annot_kws={'size': 8})
plt.title('Phân tích Tương quan của Các yếu tố Rủi ro Thanh khoản')
plt.xlabel("Biến số của Các yếu tố Rủi ro Thanh khoản")
plt.ylabel("Biến số của Các yếu tố Rủi ro Thanh khoản")
plt.savefig(config.results_path + '/heatmap_big_banks_vn.png')
#plt.show()


# 

# #### Tương quan Pearson, Spearman và Kendall chi tiết cho phân tích nhân tố trên tất cả các ngân hàng, Ngân hàng lớn, Trung bình và Nhỏ


# In[28]:


"""
Phân cụm các ngân hàng được thực hiện trong một quy trình riêng biệt sử dụng phương pháp Elbow và thuật toán KNN trên
Tổng tài sản của các ngân hàng tính đến ngày 31 tháng 12 năm 2021 bao gồm 32 ngân hàng trong số 38. 
Ba cụm đã thu được bao gồm 2 ngân hàng lớn, 10 ngân hàng trung gian và 20 ngân hàng nhỏ 
"""

# Tính toán phân cụm động
# Tính tài sản trung bình mỗi ngân hàng để xác định quy mô
avg_assets = df_new.groupby('INSTITUTIONCODE')['F077_ASSETS_TOTAL'].mean()
q33 = avg_assets.quantile(0.33)
q66 = avg_assets.quantile(0.66)

big_banks_list = avg_assets[avg_assets > q66].index.tolist()
int_banks_list = avg_assets[(avg_assets >= q33) & (avg_assets <= q66)].index.tolist()
small_banks_list = avg_assets[avg_assets < q33].index.tolist()

# Đảm bảo chúng ta có ít nhất một ngân hàng trong mỗi nhóm nếu có thể (đối với bộ dữ liệu nhỏ)
if not big_banks_list and len(avg_assets) > 0: big_banks_list = [avg_assets.index[0]]
if not int_banks_list and len(avg_assets) > 1: int_banks_list = [avg_assets.index[1]]
if not small_banks_list and len(avg_assets) > 2: small_banks_list = [avg_assets.index[2]]




# In[29]:


#Trên bộ dữ liệu hàng tháng - tất cả các ngân hàng
dataset_corr_pearson=dataset.iloc[:,2:-1].select_dtypes(include=[np.number]).corr(method='pearson', min_periods=1)
dataset_corr_pearson = dataset_corr_pearson['MLA'].reset_index()
dataset_corr_pearson.rename(columns = {'MLA':'Pearson'}, inplace = True)
dataset_corr_spearman=dataset.iloc[:,2:-1].select_dtypes(include=[np.number]).corr(method='spearman', min_periods=1)
dataset_corr_spearman  = dataset_corr_spearman['MLA'].reset_index()
dataset_corr_spearman.rename(columns = {'MLA':'Spearman'}, inplace = True)
dataset_corr_kendall=dataset.iloc[:,2:-1].select_dtypes(include=[np.number]).corr(method='kendall', min_periods=1)
dataset_corr_kendall= dataset_corr_kendall['MLA'].reset_index()
dataset_corr_kendall.rename(columns = {'MLA':'Kendall'}, inplace = True)
#df_corr_kendall

dataset_corr = pd.concat([dataset_corr_pearson,dataset_corr_spearman], axis=0)
dataset_corr = pd.concat([dataset_corr,dataset_corr_kendall], axis=0)


dataset_corr = dataset_corr_pearson.merge(dataset_corr_spearman[['index', 'Spearman']])
dataset_corr = dataset_corr.merge(dataset_corr_kendall[['index', 'Kendall']])
dataset_corr.rename(columns = {'index':'Variables'}, inplace = True)
dataset_corr.to_csv(config.monthly_correlations)
dataset_corr


# In[30]:


df = dataset.iloc[:,2:-1]
df


# In[ ]:







# In[31]:


mask = ((df_new['MLA'] > 0) & (df_new['MLA'] < 100))


# In[32]:


#trên bộ dữ liệu hàng tuần cuối cùng - tất cả các ngân hàng
df_new1 = df_new.iloc[:,2:-1][mask]
df_corr_pearson=df_new1.select_dtypes(include=[np.number]).corr(method='pearson', min_periods=1)
df_corr_pearson = df_corr_pearson['XX_MLA_CLASS2'].reset_index()
df_corr_pearson.rename(columns = {'XX_MLA_CLASS2':'Pearson'}, inplace = True)
df_corr_spearman=df_new1.select_dtypes(include=[np.number]).corr(method='spearman', min_periods=1)
df_corr_spearman  = df_corr_spearman['XX_MLA_CLASS2'].reset_index()
df_corr_spearman.rename(columns = {'XX_MLA_CLASS2':'Spearman'}, inplace = True)
df_corr_kendall=df_new1.select_dtypes(include=[np.number]).corr(method='kendall', min_periods=1)
df_corr_kendall= df_corr_kendall['XX_MLA_CLASS2'].reset_index()
df_corr_kendall.rename(columns = {'XX_MLA_CLASS2':'Kendall'}, inplace = True)
#df_corr_kendall

#pd.merge(df_corr_pearson, df_corr_spearman, df_corr_kendall, on='index')
#df_corr = pd.merge(df_corr_pearson, df_corr_spearman, how='inner', left_on='index')
df_corr = df_corr_pearson.merge(df_corr_spearman[['index', 'Spearman']])
df_corr = df_corr.merge(df_corr_kendall[['index', 'Kendall']])
df_corr.rename(columns = {'index':'Variables'}, inplace = True)
df_corr.to_csv(config.correlations_int)


# In[33]:


df_corr


# In[34]:


#Trên bộ dữ liệu hàng tuần cuối cùng Các ngân hàng lớn
mask_inst = df_new['INSTITUTIONCODE'].isin(big_banks_list)
df_new1 = df_new.iloc[:,2:-1][mask][mask_inst]
df_corr_pearson=df_new1.select_dtypes(include=[np.number]).corr(method='pearson', min_periods=1)
df_corr_pearson = df_corr_pearson['XX_MLA_CLASS2'].reset_index()
df_corr_pearson.rename(columns = {'XX_MLA_CLASS2':'Pearson'}, inplace = True)
df_corr_spearman=df_new1.select_dtypes(include=[np.number]).corr(method='spearman', min_periods=1)
df_corr_spearman  = df_corr_spearman['XX_MLA_CLASS2'].reset_index()
df_corr_spearman.rename(columns = {'XX_MLA_CLASS2':'Spearman'}, inplace = True)
df_corr_kendall=df_new1.select_dtypes(include=[np.number]).corr(method='kendall', min_periods=1)
df_corr_kendall= df_corr_kendall['XX_MLA_CLASS2'].reset_index()
df_corr_kendall.rename(columns = {'XX_MLA_CLASS2':'Kendall'}, inplace = True)
#df_corr_kendall

#pd.merge(df_corr_pearson, df_corr_spearman, df_corr_kendall, on='index')
#df_corr = pd.merge(df_corr_pearson, df_corr_spearman, how='inner', left_on='index')
df_corr = df_corr_pearson.merge(df_corr_spearman[['index', 'Spearman']])
df_corr = df_corr.merge(df_corr_kendall[['index', 'Kendall']])
df_corr.rename(columns = {'index':'Variables'}, inplace = True)
df_corr.to_csv(config.correlations_int)
#dataset_corr1


# In[35]:


df_corr


# In[36]:


dataset_corr


# In[37]:


#Trên bộ dữ liệu hàng tuần cuối cùng Các ngân hàng trung gian
mask = (df_new['MLA'] > 0) & (df_new['MLA'] < 100) & (
    df_new['INSTITUTIONCODE'].isin(int_banks_list))
df_new1 = df_new.iloc[:,2:-1][mask]
df_corr_pearson=df_new1.select_dtypes(include=[np.number]).corr(method='pearson', min_periods=1)
df_corr_pearson = df_corr_pearson['XX_MLA_CLASS2'].reset_index()
df_corr_pearson.rename(columns = {'XX_MLA_CLASS2':'Pearson'}, inplace = True)
df_corr_spearman=df_new1.select_dtypes(include=[np.number]).corr(method='spearman', min_periods=1)
df_corr_spearman  = df_corr_spearman['XX_MLA_CLASS2'].reset_index()
df_corr_spearman.rename(columns = {'XX_MLA_CLASS2':'Spearman'}, inplace = True)
df_corr_kendall=df_new1.select_dtypes(include=[np.number]).corr(method='kendall', min_periods=1)
df_corr_kendall= df_corr_kendall['XX_MLA_CLASS2'].reset_index()
df_corr_kendall.rename(columns = {'XX_MLA_CLASS2':'Kendall'}, inplace = True)
#df_corr_kendall

#pd.merge(df_corr_pearson, df_corr_spearman, df_corr_kendall, on='index')
#df_corr = pd.merge(df_corr_pearson, df_corr_spearman, how='inner', left_on='index')
df_corr = df_corr_pearson.merge(df_corr_spearman[['index', 'Spearman']])
df_corr = df_corr.merge(df_corr_kendall[['index', 'Kendall']])
df_corr.rename(columns = {'index':'Variables'}, inplace = True)
df_corr.to_csv(config.correlations_int)


# In[38]:


df_corr


# In[39]:


#Trên bộ dữ liệu hàng tuần cuối cùng Các ngân hàng nhỏ
mask = (df_new['MLA'] > 0) & (df_new['MLA'] < 100) & (
    df_new['INSTITUTIONCODE'].isin(small_banks_list))
df_new1 = df_new.iloc[:,2:-1][mask]
df_corr_pearson=df_new1.select_dtypes(include=[np.number]).corr(method='pearson', min_periods=1)
df_corr_pearson = df_corr_pearson['XX_MLA_CLASS2'].reset_index()
df_corr_pearson.rename(columns = {'XX_MLA_CLASS2':'Pearson'}, inplace = True)
df_corr_spearman=df_new1.select_dtypes(include=[np.number]).corr(method='spearman', min_periods=1)
df_corr_spearman  = df_corr_spearman['XX_MLA_CLASS2'].reset_index()
df_corr_spearman.rename(columns = {'XX_MLA_CLASS2':'Spearman'}, inplace = True)
df_corr_kendall=df_new1.select_dtypes(include=[np.number]).corr(method='kendall', min_periods=1)
df_corr_kendall= df_corr_kendall['XX_MLA_CLASS2'].reset_index()
df_corr_kendall.rename(columns = {'XX_MLA_CLASS2':'Kendall'}, inplace = True)
#df_corr_kendall

#pd.merge(df_corr_pearson, df_corr_spearman, df_corr_kendall, on='index')
#df_corr = pd.merge(df_corr_pearson, df_corr_spearman, how='inner', left_on='index')
df_corr = df_corr_pearson.merge(df_corr_spearman[['index', 'Spearman']])
df_corr = df_corr.merge(df_corr_kendall[['index', 'Kendall']])
df_corr.rename(columns = {'index':'Variables'}, inplace = True)
df_corr.to_csv(config.correlations_small)


# In[40]:


df_corr


# In[41]:


df_new.columns


# ##### Phân tích biểu đồ phân tán của Rủi ro Thanh khoản so với Các yếu tố


# In[42]:


listFactors = ['CURRENTRATIO', 'LIQASSET2DEPOSIT', 
               'TOTAL_DEPOSITS', 'CORE_DEPOSITS','GL_TO_TOTAL_DEPOSITS',
       'VOLATILEDEPOSITS2LIAB', 'NHNNBAL2TOTALDEPOSIT', 'LOAN2ASSETS',
       'LOAN2DEPOSIT', 'LOAN2COREDEPOSIT','DOMESTICDEPOSIT2ASSETS',
       'BANKSIZE','INFLATION', 'GDP',
       'GL_TO_TOTAL_FUNDING', 'EWAQ_NPL','EWAQ_NPLsNetOfProvisions',
       'EWAQ_NPLsNetOfProvisions2CoreCapital', 'NETINTERESTINCOME','LR',
       'CD_TO_TOTAL_ASSET', 'LIQASSET2TOTALASSET','ExcessShortTLiab2LongTAsset']
listVarNames = ['Tỷ lệ hiện tại', 'Tài sản thanh khoản trên Tiền gửi', 
       'Tiền gửi', 'Tiền gửi cốt lõi','Khoản vay trên Tiền gửi',
       'Tiền gửi biến động trên Nợ phải trả', 'Số dư tại NHNN trên Tiền gửi', 'Khoản vay trên Tài sản',
       'Khoản vay trên Tiền gửi', 'Khoản vay trên Tiền gửi cốt lõi','Tiền gửi nội địa trên Tài sản',
       'Quy mô Ngân hàng','Lạm phát', 'GDP',
       'Khoản vay gộp trên Nguồn vốn', 'NPL','Nợ xấu ròng sau dự phòng',
       'Nợ xấu ròng sau dự phòng trên Vốn cấp 1', 'Thu nhập lãi thuần','Lãi suất cho vay',
       'Tiền gửi cốt lõi trên Tài sản', 'Tài sản thanh khoản trên Tài sản','Thừa nợ ngắn hạn trên Tài sản dài hạn']


# In[43]:


fig = plt.figure() 
fig, axes = plt.subplots(nrows = 6, ncols = 4, figsize=(15,12)) #, sharex=True, sharey = True)
fig.suptitle('Rủi ro Thanh khoản so với Các yếu tố Rủi ro Thanh khoản của các NHTM tại Việt Nam')
ncol = 4
nrow = 6
activeCol = 0
mask = (df_new['MLA'] > 0) & (df_new['MLA'] < 100)
mask2 = (dataset['MLA'] > 0) & (dataset['MLA'] < 100)
for i in range(nrow):
    for j in range(ncol):
        #plt.subplot(ncol, nrow, activeCol)
        if listFactors[activeCol] == 'INFLATION':
            axes[i][j].scatter(dataset[mask2].loc[:,'INF'], dataset[mask2]['MLA'])
        elif listFactors[activeCol]=='NETINTERESTINCOME':
            axes[i][j].scatter(dataset[mask2].loc[:,'EWE_NetInterestIncome'], dataset[mask2]['MLA'])
        else:
            axes[i][j].scatter(df_new[mask].loc[:,listFactors[activeCol]], df_new[mask]['MLA'])
        axes[i][j].set(xlabel=listVarNames[activeCol], ylabel="MLA")
        axes[i][j].set_title(listVarNames[activeCol] + ' vs MLA')
        #axes[i][j].set_xlabel('Crosses', labelpad = 5)

        #axes[i][j].title(listVarNames[activeCol] + " vs MLA")
        #axes[i][j].xlabel(listVarNames[activeCol])
        #axes[i][j].ylabel('MLA')
        if activeCol + 1 < len(listFactors):
            activeCol=activeCol+1

#Thêm trục thanh màu riêng biệt
#cbar_ax = f.add_axes([0.85, 0.15, 0.05, 0.7])

#Autoscale none
#fig.colorbar(axes[0][0], cax=cbar_ax)

footnote = "Ghi chú: Rủi ro Thanh khoản so với Các yếu tố sử dụng bộ dữ liệu tuần, ngoại trừ Lạm phát và Thu nhập lãi thuần sử dụng bộ dữ liệu tháng"
plt.figtext(0.5, 0.01, footnote, ha="center")

plt.subplots_adjust(left=0.1,
                    bottom=0.1,
                    right=0.9,
                    top=0.9,
                    wspace=0.3,
                    hspace=1.0)
plt.savefig(config.results_path + '/heatmap_big_banks_vn.png')
#plt.show()


# In[44]:


#B5015, B5912

fig = plt.figure() 
fig, axes = plt.subplots(nrows = 6, ncols = 4, figsize=(15,12)) #, sharex=True, sharey = True)
fig.suptitle('Rủi ro Thanh khoản so với Các yếu tố Rủi ro Thanh khoản cho các NHTM Lớn tại Việt Nam')
ncol = 4
nrow = 6
activeCol = 0
mask = (df_new['MLA'] > 0) & (df_new['MLA'] < 100) & (df_new['INSTITUTIONCODE'].isin(big_banks_list))
mask2 = (dataset['MLA'] > 0) & (dataset['MLA'] < 100) & (dataset['INSTITUTIONCODE'].isin(big_banks_list))
for i in range(nrow):
    for j in range(ncol):
        #plt.subplot(ncol, nrow, activeCol)
        if listFactors[activeCol] == 'INFLATION':
            axes[i][j].scatter(dataset[mask2].loc[:,'INF'], dataset[mask2]['MLA'])
        elif listFactors[activeCol]=='NETINTERESTINCOME':
            axes[i][j].scatter(dataset[mask2].loc[:,'EWE_NetInterestIncome'], dataset[mask2]['MLA'])
        else:
            axes[i][j].scatter(df_new[mask].loc[:,listFactors[activeCol]], df_new[mask]['MLA'])
        axes[i][j].set(xlabel=listVarNames[activeCol], ylabel="MLA")
        axes[i][j].set_title(listVarNames[activeCol] + ' vs MLA')
        #axes[i][j].set_xlabel('Crosses', labelpad = 5)

        #axes[i][j].title(listVarNames[activeCol] + " vs MLA")
        #axes[i][j].xlabel(listVarNames[activeCol])
        #axes[i][j].ylabel('MLA')
        if activeCol + 1 < len(listFactors):
            activeCol=activeCol+1

#Add separate colourbar axes
#cbar_ax = f.add_axes([0.85, 0.15, 0.05, 0.7])

#Autoscale none
#fig.colorbar(axes[0][0], cax=cbar_ax)

footnote = "Note: Liquidity Risk versus Factors uses Weekly Dataset, with the exception of Inflation and Net Interest Income that use the Collected Monthly dataset"
plt.figtext(0.5, 0.01, footnote, ha="center")

plt.subplots_adjust(left=0.1,
                    bottom=0.1,
                    right=0.9,
                    top=0.9,
                    wspace=0.3,
                    hspace=1.0)
plt.show()


# In[45]:


#các ngân hàng trung gian
"""
B5412, B5512, B5213, B5413, B5613, B5014, B5914, B5115, 
B5515, B5815

"""

fig = plt.figure() 
fig, axes = plt.subplots(nrows = 6, ncols = 4, figsize=(15,12)) #, sharex=True, sharey = True)
fig.suptitle('Rủi ro Thanh khoản so với Các yếu tố Rủi ro Thanh khoản cho các NHTM Vừa tại Việt Nam')
ncol = 4
nrow = 6
activeCol = 0
mask = (df_new['MLA'] > 0) & (df_new['MLA'] < 100) & (
    (df_new['INSTITUTIONCODE']=='B5412') | (df_new['INSTITUTIONCODE']=='B5512') |
    (df_new['INSTITUTIONCODE']=='B5213') | (df_new['INSTITUTIONCODE']=='B5413') |
    (df_new['INSTITUTIONCODE']=='B5613') | (df_new['INSTITUTIONCODE']=='B5014') |
    (df_new['INSTITUTIONCODE']=='B5914') | (df_new['INSTITUTIONCODE']=='B5115') |
    (df_new['INSTITUTIONCODE']=='B5515') | (df_new['INSTITUTIONCODE']=='B5815'))
mask2 = (dataset['MLA'] > 0) & (dataset['MLA'] < 100) & ( 
    (df_new['INSTITUTIONCODE']=='B5412') | (df_new['INSTITUTIONCODE']=='B5512') |
    (df_new['INSTITUTIONCODE']=='B5213') | (df_new['INSTITUTIONCODE']=='B5413') |
    (df_new['INSTITUTIONCODE']=='B5613') | (df_new['INSTITUTIONCODE']=='B5014') |
    (df_new['INSTITUTIONCODE']=='B5914') | (df_new['INSTITUTIONCODE']=='B5115') |
    (df_new['INSTITUTIONCODE']=='B5515') | (df_new['INSTITUTIONCODE']=='B5815')    )
for i in range(nrow):
    for j in range(ncol):
        #plt.subplot(ncol, nrow, activeCol)
        if listFactors[activeCol] == 'INFLATION':
            axes[i][j].scatter(dataset[mask2].loc[:,'INF'], dataset[mask2]['MLA'])
        elif listFactors[activeCol]=='NETINTERESTINCOME':
            axes[i][j].scatter(dataset[mask2].loc[:,'EWE_NetInterestIncome'], dataset[mask2]['MLA'])
        else:
            axes[i][j].scatter(df_new[mask].loc[:,listFactors[activeCol]], df_new[mask]['MLA'])
        axes[i][j].set(xlabel=listVarNames[activeCol], ylabel="MLA")
        axes[i][j].set_title(listVarNames[activeCol] + ' vs MLA')
        #axes[i][j].set_xlabel('Crosses', labelpad = 5)

        #axes[i][j].title(listVarNames[activeCol] + " vs MLA")
        #axes[i][j].xlabel(listVarNames[activeCol])
        #axes[i][j].ylabel('MLA')
        if activeCol + 1 < len(listFactors):
            activeCol=activeCol+1

#Add separate colourbar axes
#cbar_ax = f.add_axes([0.85, 0.15, 0.05, 0.7])

#Autoscale none
#fig.colorbar(axes[0][0], cax=cbar_ax)
footnote = "Ghi chú: Rủi ro Thanh khoản so với Các yếu tố sử dụng bộ dữ liệu tuần, ngoại trừ Lạm phát và Thu nhập lãi thuần sử dụng bộ dữ liệu tháng"
plt.figtext(0.5, 0.01, footnote, ha="center")

plt.subplots_adjust(left=0.1,
                    bottom=0.1,
                    right=0.9,
                    top=0.9,
                    wspace=0.3,
                    hspace=1.0)
plt.show()


# In[46]:


#các ngân hàng nhỏ
"""
B5812, B5813, B5913, B5114, B5814, B5215, B5016, B5116, 
B5716, B5117, B5417, B5717, B5917, B5018, B5318, B5418, 
B5619, B5719, B5919, B5120
"""

fig = plt.figure() 
fig, axes = plt.subplots(nrows = 6, ncols = 4, figsize=(15,12)) #, sharex=True, sharey = True)
fig.suptitle('Rủi ro Thanh khoản so với Các yếu tố Rủi ro Thanh khoản cho các NHTM Nhỏ tại Việt Nam')
ncol = 4
nrow = 6
activeCol = 0
mask = (df_new['MLA'] > 0) & (df_new['MLA'] < 100) & (
    (df_new['INSTITUTIONCODE']=='B5812') | (df_new['INSTITUTIONCODE']=='B5813') |
    (df_new['INSTITUTIONCODE']=='B5913') | (df_new['INSTITUTIONCODE']=='B5114') |
    (df_new['INSTITUTIONCODE']=='B5814') | (df_new['INSTITUTIONCODE']=='B5215') |
    (df_new['INSTITUTIONCODE']=='B5016') | (df_new['INSTITUTIONCODE']=='B5116') |
    (df_new['INSTITUTIONCODE']=='B5716') | (df_new['INSTITUTIONCODE']=='B5117') |

    (df_new['INSTITUTIONCODE']=='B5417') | (df_new['INSTITUTIONCODE']=='B5717') |
    (df_new['INSTITUTIONCODE']=='B5917') | (df_new['INSTITUTIONCODE']=='B5018') |
    (df_new['INSTITUTIONCODE']=='B5318') | (df_new['INSTITUTIONCODE']=='B5418') |
    (df_new['INSTITUTIONCODE']=='B5619') | (df_new['INSTITUTIONCODE']=='B5719') |
    (df_new['INSTITUTIONCODE']=='B5919') | (df_new['INSTITUTIONCODE']=='B5120') )
mask2 = (dataset['MLA'] > 0) & (dataset['MLA'] < 100) & ( 
    (df_new['INSTITUTIONCODE']=='B5812') | (df_new['INSTITUTIONCODE']=='B5813') |
    (df_new['INSTITUTIONCODE']=='B5913') | (df_new['INSTITUTIONCODE']=='B5114') |
    (df_new['INSTITUTIONCODE']=='B5814') | (df_new['INSTITUTIONCODE']=='B5215') |
    (df_new['INSTITUTIONCODE']=='B5016') | (df_new['INSTITUTIONCODE']=='B5116') |
    (df_new['INSTITUTIONCODE']=='B5716') | (df_new['INSTITUTIONCODE']=='B5117') |

    (df_new['INSTITUTIONCODE']=='B5417') | (df_new['INSTITUTIONCODE']=='B5717') |
    (df_new['INSTITUTIONCODE']=='B5917') | (df_new['INSTITUTIONCODE']=='B5018') |
    (df_new['INSTITUTIONCODE']=='B5318') | (df_new['INSTITUTIONCODE']=='B5418') |
    (df_new['INSTITUTIONCODE']=='B5619') | (df_new['INSTITUTIONCODE']=='B5719') |
    (df_new['INSTITUTIONCODE']=='B5919') | (df_new['INSTITUTIONCODE']=='B5120') )  
for i in range(nrow):
    for j in range(ncol):
        #plt.subplot(ncol, nrow, activeCol)
        if listFactors[activeCol] == 'INFLATION':
            axes[i][j].scatter(dataset[mask2].loc[:,'INF'], dataset[mask2]['MLA'])
        elif listFactors[activeCol]=='NETINTERESTINCOME':
            axes[i][j].scatter(dataset[mask2].loc[:,'EWE_NetInterestIncome'], dataset[mask2]['MLA'])
        else:
            axes[i][j].scatter(df_new[mask].loc[:,listFactors[activeCol]], df_new[mask]['MLA'])
        axes[i][j].set(xlabel=listVarNames[activeCol], ylabel="MLA")
        axes[i][j].set_title(listVarNames[activeCol] + ' vs MLA')
        #axes[i][j].set_xlabel('Crosses', labelpad = 5)

        #axes[i][j].title(listVarNames[activeCol] + " vs MLA")
        #axes[i][j].xlabel(listVarNames[activeCol])
        #axes[i][j].ylabel('MLA')
        if activeCol + 1 < len(listFactors):
            activeCol=activeCol+1

#Add separate colourbar axes
#cbar_ax = f.add_axes([0.85, 0.15, 0.05, 0.7])

#Autoscale none
#fig.colorbar(axes[0][0], cax=cbar_ax)
footnote = "Note: Liquidity Risk versus Factors uses Weekly Dataset, with the exception of Inflation and Net Interest Income that use the Collected Monthly dataset"
plt.figtext(0.5, 0.01, footnote, ha="center")

plt.subplots_adjust(left=0.1,
                    bottom=0.1,
                    right=0.9,
                    top=0.9,
                    wspace=0.3,
                    hspace=1.0)
plt.show()


# In[47]:


df_new[['XX_MLA_CLASS2','01_CURR_ACC']].corr(method='pearson', min_periods=1)


# In[48]:


# #### Chọn lọc đặc trưng

# ##### (1) Kiểm tra đa cộng tuyến và tương quan đặc trưng với Nhãn


# In[49]:


#.corr()
plt.figure(figsize=(20,20))
sns.heatmap(df_factors.iloc[:,2:-1].corr(),annot=True, vmin = -1, vmax=-0.2, cmap="Greens", fmt='0.1')



# In[ ]:







# In[50]:


#### Chọn lọc đặc trưng 
listVar = ['01_CURR_ACC',
'02_TIME_DEPOSIT',
'03_SAVINGS',
'05_BANKS_DEPOSITS',
'06_BORROWING_FROM_PUBLIC',
'07_INTERBANKS_LOAN_PAYABLE',
'08_CHEQUES_ISSUED',
'09_PAY_ORDERS',
'10_FOREIGN_DEPOSITS_AND_BORROWINGS',
'11_OFF_BALSHEET_COMMITMENTS',
'13_CASH',
'14_CURRENT_ACC',
'15_SMR_ACC',
'19_BANKS_ABROAD',
'21_INTERBANK_LOANS',
'22_TREASURY_BILLS',
'24_FOREIGN_CURRENCY',
'XX_CUSTOMER_DEPOSITS',
'XX_TOTAL_LIQUID_ASSET',
'XX_BOT_BALANCE',
'XX_BAL_IN_OTHER_BANKS',
'F077_ASSETS_TOTAL',
'F125_LIAB_TOTAL',
'EWAQ_GrossLoans',
'EWAQ_Capital',
'MLA_CLASS2', #
'TOTAL_DEPOSITS'
]

colsAll = []
for i in range(len(listVar)):
    cols = [col for col in   df_new.columns if  listVar[i] in col]
    colsAll.append(cols)
print(colsAll)


# In[51]:


#X = df_new[['x1','x2','x3','x4','x5','x6','x7','x8','x9','EWL_LIQUIDITY RATING']]
"""
scaled_X = df_new[['EWL_LIQASSET_TOTAL',
'EWL_LIQLIAB_TOTAL',
'EWL_09. TOTAL DEPOSITS',

'EWL_LIQLIAB_TIMEDEPOSIT',
'EWL_Gross Loans to Total Deposits ',
'F077_ASSETS_TOTAL',
'F002_ASSET_BAL_BOT',
'LR',
'x7',
'x11']]

Y = df_new[['EWL_LIQUIDITY RATING']]
"""


# In[52]:


df_new.columns


# In[53]:


#X = df_new[['x1','x2','x3','x4','x5','x6','x7','x8','x9']]
""""
(1) The features below worked for a bank B5015 and gave accuracy between 0.5 to 0.62 depending on tuning, problem was uniform accuracy
    and uniform loss bank accuracy 0.62 wit 88 records
scaled_X = df_new[['EWL_LIQASSET_TOTAL',
'EWL_LIQLIAB_TOTAL',
'EWL_09. TOTAL DEPOSITS',
'EWL_LIQLIAB_TIMEDEPOSIT',
'EWL_Gross Loans to Total Deposits ',
'F077_ASSETS_TOTAL',
'F002_ASSET_BAL_BOT',
'LR']]
Y = df_new[['EWL_LIQUIDITY RATING']]

"""
listInst = ['B5015','B5115','B5114']

mask = ( #(df_new['INSTITUTIONCODE'] == 'B5014') |   #
        # (df_new['INSTITUTIONCODE'] == 'B5015')   #|   #acc 1.0  
         # (df_new['INSTITUTIONCODE'] == 'B5115')  |   #acc 0.75 
          # (df_new['INSTITUTIONCODE'] == 'B5015') 
          ( df_new['INSTITUTIONCODE'] == df_new['INSTITUTIONCODE'])
         #(df_new['INSTITUTIONCODE'] == 'B5919')     #
        #(df_new['INSTITUTIONCODE'] == 'B5213')
        ) 

"""
scaled_X = df_new[mask][['EWL_LIQASSET_TOTAL',
'EWL_LIQLIAB_TOTAL',
'EWL_09. TOTAL DEPOSITS',
'EWL_LIQLIAB_TIMEDEPOSIT',
'EWL_Gross Loans to Total Deposits ',
'F077_ASSETS_TOTAL',
'F002_ASSET_BAL_BOT',
'LR']]
"""
"""
scaled_X = df_new[mask][['01_CURR_ACC',
'02_TIME_DEPOSIT',
'03_SAVINGS',
'05_BANKS_DEPOSITS',
'06_BORROWING_FROM_PUBLIC',
'07_INTERBANKS_LOAN_PAYABLE',
'08_CHEQUES_ISSUED',
'09_PAY_ORDERS',
'10_FOREIGN_DEPOSITS_AND_BORROWINGS',
'11_OFF_BALSHEET_COMMITMENTS',
'13_CASH',
'14_CURRENT_ACC',
'15_SMR_ACC',
'19_BANKS_ABROAD',
'21_INTERBANK_LOANS',
'22_TREASURY_BILLS',
'24_FOREIGN_CURRENCY',
'XX_CUSTOMER_DEPOSITS',
'XX_TOTAL_LIQUID_ASSET',
'XX_BOT_BALANCE',
'XX_BAL_IN_OTHER_BANKS',
'F077_ASSETS_TOTAL',
'F125_LIAB_TOTAL',
'EWAQ_GrossLoans',
'EWAQ_Capital']]
"""



"""
scaled_X = df_new[mask][[
#'02_TIME_DEPOSIT',
#'03_SAVINGS','
#'INSTITUTIONCODE',
'XX_TOTAL_LIQUID_ASSET',
'F125_LIAB_TOTAL',
'XX_CUSTOMER_DEPOSITS',
'05_BANKS_DEPOSITS',
'02_TIME_DEPOSIT',
'03_SAVINGS',
'22_TREASURY_BILLS',
'EWAQ_GrossLoans',
'EWAQ_Capital',
'F077_ASSETS_TOTAL',
'F125_LIAB_TOTAL',
'LR',
'06_BORROWING_FROM_PUBLIC',
'07_INTERBANKS_LOAN_PAYABLE',
'19_BANKS_ABROAD',
'EWAQ_NPLsNetOfProvisions',  #đóng góp đáng kể
'GDP', #đóng góp nhỏ
'EWAQ_NPLsNetOfProvisions2CoreCapital', #đóng góp nhỏ
#'EWAQ_NPL'  đóng góp kém
#'XX_BAL_IN_OTHER_BANKS' đóng góp kém
'XX_BOT_BALANCE', #đóng góp đáng kể
'21_INTERBANK_LOANS',
'GL_TO_TOTAL_FUNDING', #tăng độ chính xác không đáng kể
'CD_TO_TOTAL_FUNDING',  #tăng độ chính xác đáng kể
#'LiqAsset2DemandLiab',
'ExcessShortTLiab2LongTAsset',
#'CD_TO_TOTAL_ASSET'
#'GL_TO_TOTAL_DEPOSITS'  #ảnh hưởng không đáng kể, giảm độ chính xác, có tương quan cao với LiqAsset2DemLiab(-0.9)
'LIQASSET2TOTALASSET'
]]
"""

scaled_X = df_new[mask][[
#'02_TIME_DEPOSIT',
#'03_SAVINGS','
#'INSTITUTIONCODE',
##'XX_TOTAL_LIQUID_ASSET',
##'F125_LIAB_TOTAL',
##'XX_CUSTOMER_DEPOSITS',
##'05_BANKS_DEPOSITS',
##'02_TIME_DEPOSIT',
##'03_SAVINGS',
##'22_TREASURY_BILLS',
##'EWAQ_GrossLoans',
##'EWAQ_Capital',
'BANKSIZE', 
#'F077_ASSETS_TOTAL',
##'F125_LIAB_TOTAL',
'LR',
##'06_BORROWING_FROM_PUBLIC',
##'07_INTERBANKS_LOAN_PAYABLE',
##'19_BANKS_ABROAD',
'EWAQ_NPLsNetOfProvisions',  #đóng góp đáng kể
'GDP', #đóng góp nhỏ
'EWAQ_NPLsNetOfProvisions2CoreCapital', #đóng góp nhỏ
#'EWAQ_NPL'  đóng góp kém
#'XX_BAL_IN_OTHER_BANKS' đóng góp kém
#'XX_BOT_BALANCE', #đóng góp đáng kể
##'21_INTERBANK_LOANS',
#'GL_TO_TOTAL_FUNDING', #tăng độ chính xác không đáng kể
#'CD_TO_TOTAL_FUNDING',  #tăng độ chính xác đáng kể   #tổng nguồn vốn bao gồm các khoản vay, ngoài tiền gửi
##'LiqAsset2DemandLiab',
'ExcessShortTLiab2LongTAsset',
'CD_TO_TOTAL_ASSET',
#'GL_TO_TOTAL_DEPOSITS'  #ảnh hưởng không đáng kể, giảm độ chính xác, có tương quan cao với LiqAsset2DemLiab(-0.9)
'LIQASSET2TOTALASSET',
#'LOAN2DEPOSIT' #,   
'LIQASSET2DEPOSIT', #RWEY
'TOTAL_DEPOSITS'
]]
#Y = df_new[mask][['EWL_LIQUIDITY RATING']]
#Y = df_new[mask][['EWL_LIQUIDITY RATING']]
Y = df_new[mask][['XX_MLA_CLASS2']]


# 


# In[ ]:







# In[54]:


# df_tmp_results


# In[55]:


factors = pd.concat([scaled_X, Y], axis = 1)
factors.columns


# In[56]:


#.corr()
plt.figure(figsize=(20,20))
#sns.heatmap(factors.corr(),annot=True, vmin = -1, vmax=-0.2, cmap="Greens", fmt='0.1')


# In[57]:


scaled_X.info()


# In[58]:


df_new.shape


# In[59]:


df_new[mask].head()


# ##### Phân tích tương quan theo Cụm (Ngân hàng Lớn, Trung bình, Nhỏ)
# 

# #### Sắp xếp đặc trưng dựa trên mức độ quan trọng


# In[60]:


df_factors = df_new.rename(columns={"CURRENTRATIO": "X1", 
                           "LIQASSET2DEPOSIT": "X2",
                           "TOTAL_DEPOSITS": "X3",
                           "CORE_DEPOSITS": "X4",
                           "LOAN2DEPOSIT": "X5",
                           "VOLATILEDEPOSITS2LIAB": "X6",
                           "NHNNBAL2TOTALDEPOSIT": "X7",
                           "LOAN2COREDEPOSIT": "X10",
                           "DOMESTICDEPOSIT2ASSETS": "X11",
                           "BANKSIZE": "X12",
                           "GDP": "X14",
                           "LOAN2ASSETS": "X15",
                           "EWAQ_NPL": "X16",
                           "EWAQ_NPLsNetOfProvisions": "X17",
                           "EWAQ_NPLsNetOfProvisions2CoreCapital": "X18",
                           "LR": "X20",
                           "CD_TO_TOTAL_ASSET": "X21",
                           "LIQASSET2TOTALASSET": "X22",
                           "ExcessShortTLiab2LongTAsset": "X23",
                           "XX_MLA_CLASS2": "Y"}, errors="raise")


# In[61]:


# Huấn luyện bộ phân loại
from sklearn.ensemble import RandomForestClassifier
clf = RandomForestClassifier(random_state=1)
clf.fit(df_factors[['X1', 
                    'X2',
                    'X3',
                    'X4',
                    'X5',
                    'X6',
                    'X7',
                    'X10',
                    'X11',
                    'X12',
                    'X14',
                    'X15',
                    'X16',
                    'X17',
                    'X18',
                    'X20',
                    'X21',
                    'X22',
                    'X23']].values, 
        df_factors['Y'].values)

# Sắp xếp chỉ mục các đặc trưng quan trọng nhất
sorted_feature_weight_idxes = np.argsort(clf.feature_importances_)[::-1] # Sắp xếp ngược

# Lấy tên và trọng số của các đặc trưng quan trọng nhất

most_important_features = np.take_along_axis(
    np.array(df_factors[['X1', 
                    'X2',
                    'X3',
                    'X4',
                    'X5',
                    'X6',
                    'X7',
                    'X10',
                    'X11',
                    'X12',
                    'X14',
                    'X15',
                    'X16',
                    'X17',
                    'X18',
                    'X20',
                    'X21',
                    'X22',
                    'X23','Y']].iloc[:, 1:20].columns.tolist()), 
    sorted_feature_weight_idxes, axis=0)
most_important_weights = np.take_along_axis(
    np.array(clf.feature_importances_), 
    sorted_feature_weight_idxes, axis=0)

# Hiển thị
list(zip(most_important_features, most_important_weights))

# [('Feature1', 0.59), ('Feature2', 0.41)]
#source:https://gist.github.com/YousefGh/f6c42d5384cb53ac159082415fe43faa#file-kmeans_interp11-py


# In[62]:


import matplotlib.pyplot as plt
plt.barh(most_important_features, most_important_weights)
plt.xlabel('Most Important Weights')
plt.ylabel('Most Important Features')
plt.title('Feature Importance ')
plt.show()


# #### Xác nhận các đặc trưng 


# In[ ]:







# In[63]:


#fig, ax = plt.subplots()
#fig.suptitle('A single ax with no data')
#fig, axes = plt.subplots(2, 2)
#fig.suptitle('2 row x 2 columns axes with no dat')
#fig, ax = plt.subplots(2, 2)
fig, axes = plt.subplots(2, 4, sharex=True, figsize=(14,7))
fig.suptitle('Benchmarking Bank B5916 with Industry Prior to its Failure in August 2018')
#axes[0].set_title('Title of the first chart')

#sns.barplot(ax=axes[0], x=bulbasaur.index, y=bulbasaur.values)
#axes[0].set_title(bulbasaur.name)
df_new['Core Dep./Dep.'] = df_new['CD_TO_TOTAL_DEPOSIT']
df_new['Net NPLs'] = df_new['EWAQ_NPLsNetOfProvisions']
df_new['Liq. Assets/Assets'] = df_new['LIQASSET2TOTALASSET']
df_new['Liq. Assets/Deposits'] = df_new['LIQASSET2DEPOSIT']
df_new['Net NPLs/Core Cap.'] = df_new['EWAQ_NPLsNetOfProvisions2CoreCapital']
df_new['GL/Deposits'] = df_new['GL_TO_TOTAL_DEPOSITS']
mask_bankM = (df_new['INSTITUTIONCODE']=='B5916')
sns.lineplot(ax=axes[0,0], x=df_new['REPORTINGDATE'],y=df_new['Core Dep./Dep.'],label="TZ Banks", color='b')
sns.lineplot(ax=axes[0,0], x=df_new[mask_bankM]['REPORTINGDATE'],y=df_new[mask_bankM]['Core Dep./Dep.'], label="Bank B5916", color='r')
axes[0,0].set_title('Core Deposits to Deposits')
#axes[0,0].set_ylabels('Core Deposits/Total Assets', size = 12)

sns.lineplot(ax=axes[0,1],x=df_new['REPORTINGDATE'],y=df_new['Net NPLs'],label="TZ Banks",color='b')
sns.lineplot(ax=axes[0,1],x=df_new[mask_bankM]['REPORTINGDATE'],y=df_new[mask_bankM]['Net NPLs'], label="Bank B5916", color='r')
axes[0,1].axhline(0.05, color='r', linestyle='--')
axes[0,1].set_title('Net NPLs')
#axes[0,1].set_ylabels('Net NPLs', size = 12)
sns.lineplot(ax=axes[0,2], x=df_new[df_new['LIQASSET2TOTALASSET']<1.5]['REPORTINGDATE'],y=df_new[df_new['Liq. Assets/Assets']<1.5]['Liq. Assets/Assets'],label="TZ Banks",color='b')
sns.lineplot(ax=axes[0,2], x=df_new[mask_bankM]['REPORTINGDATE'],y=df_new[mask_bankM]['Liq. Assets/Assets'], label="Bank B5916", color='r')
axes[0,2].set_title('Liquid Assets to Assets')
#axes[1,0].set_ylabels('Liquid Assets/Assets', size = 12)
mask_all = (df_new['LIQASSET2DEPOSIT']> -2) & (df_new['LIQASSET2DEPOSIT']<2)
sns.lineplot(ax=axes[0,3],x=df_new[mask_all]['REPORTINGDATE'],y=df_new[mask_all]['Liq. Assets/Deposits'],label="TZ Banks",color='b')
sns.lineplot(ax=axes[0,3],x=df_new[mask_bankM]['REPORTINGDATE'],y=df_new[mask_bankM]['Liq. Assets/Deposits'], label="Bank B5916", color='r')
axes[0,3].set_title('Liquid Assets to Deposits')
#axes[1,1].set_ylabels('Liquid Assets/Deposits', size = 12)
sns.lineplot(ax=axes[1,0],x=df_new['REPORTINGDATE'],y=df_new['Net NPLs/Core Cap.'],label="TZ Banks", color='b')
sns.lineplot(ax=axes[1,0],x=df_new[mask_bankM]['REPORTINGDATE'],y=df_new[mask_bankM]['Net NPLs/Core Cap.'], label="Bank B5916", color='r')
axes[1,0].set_title('Net NPLs to Core Capital')
#axes[2,0].set_ylabels('Net NPLs/Core Capital', size = 12)
sns.lineplot(ax=axes[1,1],x=df_new['REPORTINGDATE'],y=df_new['MLA'],label="TZ Banks", color='b')
sns.lineplot(ax=axes[1,1],x=df_new[mask_bankM]['REPORTINGDATE'],y=df_new[mask_bankM]['MLA'], label="Bank B5916", color='r')
axes[1,1].axhline(20, color='r', linestyle='--')
axes[1,1].set_title('MLA')

mask_bankM = (df_new['INSTITUTIONCODE']=='B5916')
mask = ((df_new['GL_TO_TOTAL_DEPOSITS']>-3) & (df_new['GL_TO_TOTAL_DEPOSITS']<3))
sns.lineplot(ax=axes[1,2],x=df_new['REPORTINGDATE'],y=df_new[mask]['GL/Deposits'],label="Banks in TZ", color='b')
sns.lineplot(ax=axes[1,2],x=df_new[mask_bankM]['REPORTINGDATE'],y=df_new[mask_bankM][mask]['GL/Deposits'], label="Bank B5916", color='r')
axes[1,2].axhline(0.80, color='r', linestyle='--')
axes[1,2].set_title('Gross Loans to Deposits')

mask1  = ((df_new['INSTITUTIONCODE']=='B5916')&(df_new['REPORTINGDATE']<='25-FEB-2017'))
mask2  = ((df_new['INSTITUTIONCODE']=='B5916')&(df_new['REPORTINGDATE']>'25-FEB-2017'))
sns.lineplot(ax=axes[1,3],x=df_new[mask1]['REPORTINGDATE'],y=df_new[mask1]['MLA'], label="Negative Liquidity Risk",color = 'b')
sns.lineplot(ax=axes[1,3],x=df_new[mask2]['REPORTINGDATE'],y=df_new[mask2]['MLA'], label="Positive Liquidity Risk",color='r')
axes[1,3].axhline(20, color='r', linestyle='--')
axes[1,3].set_title('MLA trends')
#axes[2,1].set_ylabels('MLA', size = 12)
#fig.text(0.5, 0.04, 'Reporting Date', ha='center')
#fig.text(0.04, 0.5, 'common Y', va='center', rotation='vertical')

footnote = "Note: Bank B5916 had a seemingly good MLA 3 years prior to its failure but practically was under Liquidity Risk which is revealed by poor performanc in Liquidity Risk factors"
plt.figtext(0.5, 0.01, footnote, ha="center")
# Adjust the spacing between subplots
plt.subplots_adjust(wspace=0.4)

# Add space between the title and the plots
plt.tight_layout()

plt.plot()



# In[64]:


#KHOẢN VAY TRÊN TIỀN GỬI
mask_bankM = (df_new['INSTITUTIONCODE']=='B5916')
mask = ((df_new['GL_TO_TOTAL_DEPOSITS']>-3) & (df_new['GL_TO_TOTAL_DEPOSITS']<3))
sns.lineplot(x=df_new['REPORTINGDATE'],y=df_new[mask]['GL_TO_TOTAL_DEPOSITS'],label="Commercial Banks in TZ", color='b')
sns.lineplot(x=df_new[mask_bankM]['REPORTINGDATE'],y=df_new[mask_bankM][mask]['GL_TO_TOTAL_DEPOSITS'], label="Bank B5916", color='r')
#plt.axhline(20, color='r', linestyle='--')
plt.title('Benchmarking Gross Loan to Deposit in Bank B5916 prior to failure')
plt.ylabel('Gloss Loan to Total Deposits')
plt.xlabel('Reporting Periods')
plt.legend()
plt.show()


# In[65]:


#TIỀN GỬI CỐT LÕI TRÊN TỔNG TIỀN GỬI
mask_bankM = (df_new['INSTITUTIONCODE']=='B5916')
sns.lineplot(x=df_new['REPORTINGDATE'],y=df_new['CD_TO_TOTAL_DEPOSIT'],label="Commercial Banks in TZ", color='b')
sns.lineplot(x=df_new[mask_bankM]['REPORTINGDATE'],y=df_new[mask_bankM]['CD_TO_TOTAL_DEPOSIT'], label="Bank B5916", color='r')
#plt.axhline(20, color='r', linestyle='--')
plt.title('Benchmarking Deposit Structure in Bank B5916 prior to failure')
plt.ylabel('Core Deposit to Total Deposit')
plt.xlabel('Reporting Periods')
plt.legend()
plt.show()


# In[66]:


#Xu hướng Thanh khoản Ngân hàng B5916
mask1  = ((df_new['INSTITUTIONCODE']=='B5916')&(df_new['REPORTINGDATE']<='25-FEB-2017'))
mask2  = ((df_new['INSTITUTIONCODE']=='B5916')&(df_new['REPORTINGDATE']>'25-FEB-2017'))
plt.plot(df_new[mask1]['REPORTINGDATE'],df_new[mask1]['MLA'], color = 'b')
plt.plot(df_new[mask2]['REPORTINGDATE'],df_new[mask2]['MLA'], color='r')
plt.axhline(20, color='r', linestyle='--')
plt.title('Liquidity Trends in Bank B5916 prior to Failure')
plt.ylabel('MLA')
plt.xlabel('Reporting Periods')
plt.show()


# In[67]:


#Nợ xấu ròng sau dự phòng
mask1  = ((df_new['INSTITUTIONCODE']=='B5916')&(df_new['REPORTINGDATE']<='30-NOV-2013'))
mask2  = ((df_new['INSTITUTIONCODE']=='B5916')&(df_new['REPORTINGDATE']>'30-NOV-2013'))
plt.plot(df_new[mask1]['REPORTINGDATE'],df_new[mask1]['EWAQ_NPLsNetOfProvisions'], color = 'b')
plt.plot(df_new[mask2]['REPORTINGDATE'],df_new[mask2]['EWAQ_NPLsNetOfProvisions'], color='r')
plt.axhline(0.05, color='r', linestyle='--')
plt.title('Trends of NPL Net of Provisions in Bank B5916 prior to failure')
plt.ylabel('NPL Net of Provisions')
plt.xlabel('Reporting Periods')
plt.show()


# In[68]:


#Chất lượng Danh mục Tín dụng
mask_bankM = (df_new['INSTITUTIONCODE']=='B5916')
sns.lineplot(x=df_new['REPORTINGDATE'],y=df_new['EWAQ_NPLsNetOfProvisions'],label="Commercial Banks in TZ",color='b')
sns.lineplot(x=df_new[mask_bankM]['REPORTINGDATE'],y=df_new[mask_bankM]['EWAQ_NPLsNetOfProvisions'], label="Bank B5916", color='r')
plt.axhline(0.05, color='r', linestyle='--')
plt.title('Benchmarking Quality of Credit in Bank B5916 prior to failure')
plt.ylabel('NPL Net of Provisions')
plt.xlabel('Reporting Periods')
plt.legend()
plt.show()


# In[69]:


#Tài sản lỏng trên tổng tài sản
mask_bankM = (df_new['INSTITUTIONCODE']=='B5916')
sns.lineplot(x=df_new[df_new['LIQASSET2TOTALASSET']<1.5]['REPORTINGDATE'],y=df_new[df_new['LIQASSET2TOTALASSET']<1.5]['LIQASSET2TOTALASSET'],label="Commercial Banks in TZ",color='b')
sns.lineplot(x=df_new[mask_bankM]['REPORTINGDATE'],y=df_new[mask_bankM]['LIQASSET2TOTALASSET'], label="Bank B5916", color='r')
#plt.axhline(0.05, color='r', linestyle='--')
plt.title('Benchmarking Assets Structure in Bank B5916 prior to failure')
plt.ylabel('Liquid Asset to Total Assets')
plt.xlabel('Reporting Periods')
plt.legend()
plt.show()


# In[70]:


#Tài sản lỏng trên tiền gửi
mask_bankM = (df_new['INSTITUTIONCODE']=='B5916')
mask_all = (df_new['LIQASSET2DEPOSIT']> -2) & (df_new['LIQASSET2DEPOSIT']<2)
sns.lineplot(x=df_new[mask_all]['REPORTINGDATE'],y=df_new[mask_all]['LIQASSET2DEPOSIT'],label="Commercial Banks in TZ",color='b')
sns.lineplot(x=df_new[mask_bankM]['REPORTINGDATE'],y=df_new[mask_bankM]['LIQASSET2DEPOSIT'], label="Bank B5916", color='r')
#plt.axhline(0.05, color='r', linestyle='--')
plt.title('Benchmarking Liquid Assets to Deposits in Bank B5916 prior to failure')
plt.ylabel('Liquid Asset to Deposits Ratio')
plt.xlabel('Reporting Periods')
plt.legend()
plt.show()


# In[71]:


#TIỀN GỬI CỐT LÕI TRÊN TỔNG TÀI SẢN #Tính ổn định của Tiền gửi 
mask_bankM = (df_new['INSTITUTIONCODE']=='B5916')
sns.lineplot(x=df_new['REPORTINGDATE'],y=df_new['CD_TO_TOTAL_ASSET'],label="Commercial Banks in TZ",color='b')
sns.lineplot(x=df_new[mask_bankM]['REPORTINGDATE'],y=df_new[mask_bankM]['CD_TO_TOTAL_ASSET'], label="Bank B5916", color='r')
#plt.axhline(0.05, color='r', linestyle='--')
plt.title('Benchmarking Trends of Funding Structure in Bank B5916 prior to failure')
plt.ylabel('Core Deposit to Total Assets')
plt.xlabel('Reporting Periods')
plt.legend()
plt.show()


# In[72]:


mask_bankM = (df_new['INSTITUTIONCODE']=='B5916')
sns.lineplot(x=df_new['REPORTINGDATE'],y=df_new['EWAQ_NPLsNetOfProvisions2CoreCapital'],label="Commercial Banks in TZ")
sns.lineplot(x=df_new[mask_bankM]['REPORTINGDATE'],y=df_new[mask_bankM]['EWAQ_NPLsNetOfProvisions2CoreCapital'], label="Bank B5916")
plt.axhline(0.05, color='r', linestyle='--')
plt.title('Trends of NPL Net of Provisions To Core Capital in Bank B5916 prior to failure')
plt.ylabel('NPL Net of Provisions to Core Capital')
plt.xlabel('Reporting Periods')
plt.legend()
plt.show()


# In[73]:


mask_bankM = (df_new['INSTITUTIONCODE']=='B5916')
sns.lineplot(x=df_new['REPORTINGDATE'],y=df_new['MLA'],label="Commercial Banks in TZ", color='b')
sns.lineplot(x=df_new[mask_bankM]['REPORTINGDATE'],y=df_new[mask_bankM]['MLA'], label="Bank B5916", color='r')
plt.axhline(20, color='r', linestyle='--')
plt.title('Benchmarking Liquidity in Bank B5916 prior to failure')
plt.ylabel('Minimum Liquid Assets Ratio')
plt.xlabel('Reporting Periods')
plt.legend()
plt.show()


# In[74]:


#Nợ xấu ròng sau dự phòng trên Vốn cấp 1
mask1  = ((df_new['INSTITUTIONCODE']=='B5916')&(df_new['REPORTINGDATE']<='30-NOV-2013'))
mask2  = ((df_new['INSTITUTIONCODE']=='B5916')&(df_new['REPORTINGDATE']>'30-NOV-2013'))
plt.plot(df_new[mask1]['REPORTINGDATE'],df_new[mask1]['EWAQ_NPLsNetOfProvisions'], color = 'b')
plt.plot(df_new[mask2]['REPORTINGDATE'],df_new[mask2]['EWAQ_NPLsNetOfProvisions'], color='r')
plt.axhline(0.05, color='r', linestyle='--')
plt.title('Trends of NPL Net of Provisions in Bank B5916 prior to failure')
plt.ylabel('NPL Net of Provisions')
plt.xlabel('Reporting Periods')
plt.show()


# In[ ]:







# In[75]:


factors = pd.concat([scaled_X, Y], axis = 1)
factors.columns


# In[ ]:







# In[ ]:







# In[76]:


scaled_X.info()


# In[77]:


#df_new['MLAclass']=df_new['MLA'].apply(lambda x: 1 if x > 80 else)
#x*10 if x<2 elif x<4 x**2 else x+10


# **Chọn lọc Đặc trưng và Nhãn**


# In[78]:


#20
#X = df_new[['x1','x2','x3','x4','x5','x6','x7','x8','x9']]

listInst = ['B5015','B5115','B5114']

mask = ( #(df_new['INSTITUTIONCODE'] == 'B5014') |   #
        # (df_new['INSTITUTIONCODE'] == 'B5015')   #|   #acc 1.0   
         # (df_new['INSTITUTIONCODE'] == 'B5115')  |   #acc 0.75  
          # (df_new['INSTITUTIONCODE'] == 'B5015') 
          ( df_new['INSTITUTIONCODE'] == df_new['INSTITUTIONCODE'])
         #(df_new['INSTITUTIONCODE'] == 'B5919')     #
        #(df_new['INSTITUTIONCODE'] == 'B5213')
        ) 

"""
scaled_X = df_new[mask][['EWL_LIQASSET_TOTAL',
'EWL_LIQLIAB_TOTAL',
'EWL_09. TOTAL DEPOSITS',
'EWL_LIQLIAB_TIMEDEPOSIT',
'EWL_Gross Loans to Total Deposits ',
'F077_ASSETS_TOTAL',
'F002_ASSET_BAL_BOT',
'LR']]
"""
"""
scaled_X = df_new[mask][['01_CURR_ACC',
'02_TIME_DEPOSIT',
'03_SAVINGS',
'05_BANKS_DEPOSITS',
'06_BORROWING_FROM_PUBLIC',
'07_INTERBANKS_LOAN_PAYABLE',
'08_CHEQUES_ISSUED',
'09_PAY_ORDERS',
'10_FOREIGN_DEPOSITS_AND_BORROWINGS',
'11_OFF_BALSHEET_COMMITMENTS',
'13_CASH',
'14_CURRENT_ACC',
'15_SMR_ACC',
'19_BANKS_ABROAD',
'21_INTERBANK_LOANS',
'22_TREASURY_BILLS',
'24_FOREIGN_CURRENCY',
'XX_CUSTOMER_DEPOSITS',
'XX_TOTAL_LIQUID_ASSET',
'XX_BOT_BALANCE',
'XX_BAL_IN_OTHER_BANKS',
'F077_ASSETS_TOTAL',
'F125_LIAB_TOTAL',
'EWAQ_GrossLoans',
'EWAQ_Capital']]
"""



"""
scaled_X = df_new[mask][[
#'02_TIME_DEPOSIT',
#'03_SAVINGS','
#'INSTITUTIONCODE',
'XX_TOTAL_LIQUID_ASSET',
'F125_LIAB_TOTAL',
'XX_CUSTOMER_DEPOSITS',
'05_BANKS_DEPOSITS',
'02_TIME_DEPOSIT',
'03_SAVINGS',
'22_TREASURY_BILLS',
'EWAQ_GrossLoans',
'EWAQ_Capital',
'F077_ASSETS_TOTAL',
'F125_LIAB_TOTAL',
'LR',
'06_BORROWING_FROM_PUBLIC',
'07_INTERBANKS_LOAN_PAYABLE',
'19_BANKS_ABROAD',
'EWAQ_NPLsNetOfProvisions',  #significant contribution
'GDP', #little contribution
'EWAQ_NPLsNetOfProvisions2CoreCapital', #little contribution
#'EWAQ_NPL'  poor contribution
#'XX_BAL_IN_OTHER_BANKS' poor contribution
'XX_BOT_BALANCE', #significant contribution
'21_INTERBANK_LOANS',
'GL_TO_TOTAL_FUNDING', #not very significant accuracy boost
'CD_TO_TOTAL_FUNDING',  #significant accuracy boost
#'LiqAsset2DemandLiab',
'ExcessShortTLiab2LongTAsset',
#'CD_TO_TOTAL_ASSET'
#'GL_TO_TOTAL_DEPOSITS'  #insignificant impact, reduction in accuracy, has high correlation with LiqAsset2DemLiab(-0.9)
'LIQASSET2TOTALASSET'
]]
"""
scaled_X = df_new[[
'REPORTINGDATE',    
'INSTITUTIONCODE', 
#scaled_X = df_new[mask][[
#'02_TIME_DEPOSIT',
#'03_SAVINGS','
#'INSTITUTIONCODE',
##'XX_TOTAL_LIQUID_ASSET',
##'F125_LIAB_TOTAL',
##'XX_CUSTOMER_DEPOSITS',
##'05_BANKS_DEPOSITS',
##'02_TIME_DEPOSIT',
##'03_SAVINGS',
##'22_TREASURY_BILLS',
##'EWAQ_GrossLoans',
##'EWAQ_Capital',
'BANKSIZE', 
#'F077_ASSETS_TOTAL',
##'F125_LIAB_TOTAL',
'LR',   
##'06_BORROWING_FROM_PUBLIC',
##'07_INTERBANKS_LOAN_PAYABLE',
##'19_BANKS_ABROAD',
'EWAQ_NPLsNetOfProvisions',  #significant contribution
#'GDP', #little contribution
'EWAQ_NPLsNetOfProvisions2CoreCapital', #little contribution
'EWAQ_NPL',  #poor contribution
#'XX_BAL_IN_OTHER_BANKS' poor contribution
#'XX_BOT_BALANCE', #significant contribution
##'21_INTERBANK_LOANS',
#'GL_TO_TOTAL_FUNDING', #not very significant accuracy boost
#'CD_TO_TOTAL_FUNDING',  #significant accuracy boost   #total funding includes loans, other than just deposit
##'LiqAsset2DemandLiab',
'ExcessShortTLiab2LongTAsset',
'CD_TO_TOTAL_ASSET',
#'GL_TO_TOTAL_DEPOSITS'  #insignificant impact, reduction in accuracy, has high correlation with LiqAsset2DemLiab(-0.9)
'LIQASSET2TOTALASSET',
#'LOAN2DEPOSIT' #,   
'LIQASSET2DEPOSIT', #RWEY
'TOTAL_DEPOSITS'
]]
#Y = df_new[mask][['EWL_LIQUIDITY RATING']]
#Y = df_new[mask][['EWL_LIQUIDITY RATING']]
#Y = df_new[mask][['XX_MLA_CLASS2']]
Y = df_new[['XX_MLA_CLASS2']]


# In[79]:


scaled_X.shape


# In[80]:


#df_X = dataset[['x7','x11','x8','EWL_Core Deposits to Total Funding','EWL_Gross Loans to Total Deposits ','F006_ASSET_BAL_OTHER_BANKS','F014_ASSET_INV_DEBT_SECURITIES_TBILLS','INF','LR','EWL_LIQASSET_TBILLS','EWL_LIQASSET_TOTAL','LiqRisk','EWL_LIQUIDITY RATING','MLA']]
#X = df_new[['x7','x11','x8','EWL_Core Deposits to Total Funding']] #,'EWL_Gross Loans to Total Deposits ','F006_ASSET_BAL_OTHER_BANKS','F014_ASSET_INV_DEBT_SECURITIES_TBILLS','INF','LR','EWL_LIQASSET_TBILLS','EWL_LIQASSET_TOTAL']]
#Y = df_new[['LiqRisk']]

#'LiqRisk','EWL_LIQUIDITY RATING','MLA'


# In[81]:


#Xuất Đầu vào và Nhãn Mô hình
scaled_X.to_csv(config.model_inputs_X) #("inputs.csv")
Y.to_csv(config.model_inputs_Y) #("labels.csv")


# In[ ]:





