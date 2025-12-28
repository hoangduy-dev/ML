#!/usr/bin/env python
# coding: utf-8

# In[17]:


# ### Chương trình 1 trên 3
# ### Mục đích: Chuẩn bị dữ liệu để có được bộ dữ liệu hàng tuần cho phân tích nhân tố.
# ### Đầu vào: dữ liệu đã thu thập
# ### Đầu ra: bộ dữ liệu hàng tuần cuối cùng cho phân tích nhân tố ( data\\final\\proposed_dataset_27122025.csv)
# 

# #### Cài đặt thư viện


# In[18]:


get_ipython().system('pip install --upgrade xlrd')


# In[19]:


get_ipython().system('pip install xlwt')


# In[20]:


# !pip install IO


# In[21]:


#get_ipython().system('pip install pandas')


# In[22]:


#get_ipython().system('pip install matplotlib')


# #### Nhập thư viện


# In[23]:


#thư viện sơ bộ
import preparation
from preparation import install_missing_packages
install_missing_packages()
import numpy as np
import pandas as pd
import matplotlib 
import matplotlib.pyplot as plt
from datetime import datetime
import seaborn as sns
try:
    import google.colab
    IN_COLAB = True
except:
    IN_COLAB = False
from io import StringIO    
from scipy.optimize import curve_fit
import warnings 
import config_unix_filesystem as config
from config_unix_filesystem import check_model_results_file
from config_unix_filesystem import check_if_exist_or_create_folders
from config_unix_filesystem import check_data_files_I


# #### kiểm tra cấu hình và dữ liệu nguồn


# In[24]:


check_data_files_I()
check_if_exist_or_create_folders()
check_model_results_file()


# #### Tải dữ liệu từ tệp

# **Nhập dữ liệu thứ cấp về thanh khoản từ nguồn**

# 


# In[25]:


# Tải dữ liệu hàng tuần từ nguồn vào khung dữ liệu pandas 
df_new=pd.read_csv(config.weeklyDataWbook)
unnamedCols = [col for col in df_new.columns if 'Unnamed' in col]
df_new.drop(columns=unnamedCols, inplace=True)
# df1 = pd.read_excel(config.file1, sheet_name= [0, 1, 2, 3, 4, 5, 6])
# df2 = pd.read_excel(config.file2, sheet_name= [0, 1, 2, 3, 4, 5, 6])


# In[26]:


# #Gộp các phần dữ liệu thanh khoản hàng tuần
# df_new = pd.concat([df1[0], df1[1],df1[2],df1[3],df1[4],df1[5],df1[6],df2[0], df2[1],df2[2],df2[3],df2[4],df2[5],df2[6]], axis=0)


# In[27]:


#xem kích thước dataframe
df_new.shape    # number of weekly submission rows before sampling commercial banks


# In[28]:


#xem các cột trong dataframe
df_new.columns


# In[29]:


#df_new.to_csv(config.weeklyDataWbook)


# In[30]:


#xem dữ liệu 
df_new.head(3)


# In[31]:


# Explore shape
#df1[0].shape


# #### Lấy mẫu (các ngân hàng thương mại tồn tại trong giai đoạn rà soát)
# #### Data was anonymised upon collection by changing bank codes from AXXX into BXXXX to conceal banks identity
# #### Các ngân hàng ngoài mẫu đều được gán mã = 'Unsampled'


# In[32]:


df_new['INSTITUTIONCODE'].unique()


# In[33]:


# lọc một ngân hàng và thử pivot
mask = (df_new['INSTITUTIONCODE']=='B5114')&(df_new['REPORTINGDATE']=='2010-01-15')
df_new[mask].to_csv(config.weekly_dataset)


# In[34]:


# view sorted values by REPORTINGDATE and INSTITUTIONCODE
df_new.sort_values(by=['REPORTINGDATE','INSTITUTIONCODE'])
#df.sort_values(by=['col1', 'col2'])


# #### Bỏ các dòng có INSTITUTIONCODE='Unsampled' để giữ lại Mẫu Mục tiêu


# In[35]:


df_new = df_new.dropna(subset=['INSTITUTIONCODE'])
df_new = df_new[df_new['INSTITUTIONCODE'] != 'Unsampled']
#'Unsampled' is an institutioncode assigned to all institutions out of sample


# In[36]:


# Xuất dataframe sang định dạng csv và lưu vào đĩa, để phân tích các kết quả trung gian
df_new.to_csv(config.file3)


# In[37]:


#nhập tệp đã xuất 
dfX = pd.read_csv(config.file3)   #one dataframe with all liquidity data
unnamedCols2 = [col for col in dfX.columns if 'Unnamed' in str(col)]
dfX.drop(columns=unnamedCols2, inplace=True)


# In[38]:


#view data 
dfX.head(5)


# In[39]:


#xem các cột
dfX.columns


# #### Derive Amount Variable fom Asset and Liability Variables


# In[40]:


#tính biến AMOUNT từ ASSET_AMOUNT và LIABILITY_AMOUNT
mask1 = (dfX['DESC_NO'] <= 12) 
dfX['AMOUNT']=np.where(mask1,dfX['LIABILITY_AMT'],dfX['ASSET_AMOUNT'])


# In[41]:


#dfX.head()
mask = (dfX['INSTITUTIONCODE']=='B5412')&(dfX['REPORTINGDATE']=='2010-01-15')
dfX[mask].sort_values(by=['DESC_NO'])


# #### Chuyển đổi dữ liệu: Pivot dữ liệu thành định dạng Chuỗi thời gian


# In[42]:


dfX_01 = dfX.pivot_table(index=['INSTITUTIONCODE','REPORTINGDATE'], columns=['DESC_NO'], values='AMOUNT')
dfX_01 


# #### Chú thích dữ liệu (Bộ dữ liệu thanh khoản hàng tuần)


# In[43]:


#df_annot[['SN','LABEL_NAME']]
dfX_01.rename(columns={1: "01_CURR_ACC", 
                    2: "02_TIME_DEPOSIT",
                    3: "03_SAVINGS",
                    4: "04_OTHER_DEPOSITS",
                    5: "05_BANKS_DEPOSITS",
                    6: "06_BORROWING_FROM_PUBLIC",
                    7: "07_INTERBANKS_LOAN_PAYABLE",
                    8: "08_CHEQUES_ISSUED",
                    9: "09_PAY_ORDERS",
                    10:"10_FOREIGN_DEPOSITS_AND_BORROWINGS",
                    11:"11_OFF_BALSHEET_COMMITMENTS",
                    12:"12_OTHER_LIABILITIES",
                    13:"13_CASH",
                    14:"14_CURRENT_ACC",
                    15:"15_SMR_ACC",
                    16:"16_FOREIGN CURRENCY",
                    17:"17_OTHER DEPOSITS",
                    18:"18_NHTM_VN",
                    19:"19_BANKS_ABROAD",
                    20:"20_CHEQUES_ITEMS_FOR_CLEARING",
                    21:"21_INTERBANK_LOANS",
                    22:"22_TREASURY_BILLS",
                    23:"23_OTHER_GOV_SECURITIES",
                    24:"24_FOREIGN_CURRENCY",
                    25:"25_COMMERCIAL_BILLS",
                    26:"26_PROMISSORY_NOTES"
                    },inplace=True)


# In[44]:


#1.5 bộ dữ liệu với tên cột xác định
dfX_02 = dfX_01.copy()
dfX_02 = dfX_02.reset_index()
dfX_02


# In[45]:


#import config
print(config.file7)


# In[46]:


#sao lưu dữ liệu trong các tệp từ phân tích dữ liệu trung gian  
dfX_02.to_csv(config.file5)
dfX_03 = pd.read_csv(config.file5)
unnamedCols2 = [col for col in dfX_03.columns if 'Unnamed' in str(col)]
dfX_03.drop(columns=unnamedCols2, inplace=True)


# In[47]:


dfX_03  #.shape  #(31589, 28)


# #### Tính toán các biến phái sinh


# In[48]:


#1.6 bộ dữ liệu đã chuyển đổi bao gồm các biến được tính toán với tiền tố XX
#transform
def totalDeposits(f01, f02, f03, f04):
  return f01 + f02 + f03 + f04
def totalLiquidLiab(f01,f05, f06, f07, f08, f09, f10, f11, f12):
  return f01 + f05 + f06 + f07 + f08 + f09 + f10 + f11 + f12
def botBalance(f14, f15,f16,f17):
  return f14 + f15 + f16 + f17
def balOtherBanks(f18,f19):
  return f18+f19
def totalLiqAssets(f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23, f24, f25, f26):
  return f13 + f14 + f15 + f16 + f17 + f18 + f19 + f20 + f21 + f22 + f23 + f24 + f25 + f26

dfX_03['XX_CUSTOMER_DEPOSITS'] =dfX_03.apply(lambda x: totalDeposits(x['01_CURR_ACC'],x['02_TIME_DEPOSIT'],x['03_SAVINGS'],x['04_OTHER_DEPOSITS']), axis=1 )
dfX_03['XX_TOTAL_LIQUID_LIAB']=dfX_03.apply(lambda x: totalLiquidLiab(x['XX_CUSTOMER_DEPOSITS'],
                                                                         x['05_BANKS_DEPOSITS'],
                                                                         x['06_BORROWING_FROM_PUBLIC'],
                                                                         x['07_INTERBANKS_LOAN_PAYABLE'],
                                                                         x['08_CHEQUES_ISSUED'],
                                                                         x['09_PAY_ORDERS'],
                                                                         x['10_FOREIGN_DEPOSITS_AND_BORROWINGS'],
                                                                         x['11_OFF_BALSHEET_COMMITMENTS'],
                                                                         x['12_OTHER_LIABILITIES']), axis=1 )
dfX_03['XX_NHNN_BALANCE']=dfX_03.apply(lambda x: botBalance(x['14_CURRENT_ACC'], x['15_SMR_ACC'], x['16_FOREIGN CURRENCY'], x['17_OTHER DEPOSITS']),axis=1)
dfX_03['XX_BAL_IN_OTHER_BANKS']=dfX_03.apply(lambda x: balOtherBanks(x['18_NHTM_VN'],x['19_BANKS_ABROAD']),axis =1)
dfX_03['XX_TOTAL_LIQUID_ASSET']=dfX_03.apply(lambda x: totalLiqAssets(x["13_CASH"],
                                                                      x["14_CURRENT_ACC"],
                                                                      x["15_SMR_ACC"],
                                                                      x["16_FOREIGN CURRENCY"],
                                                                      x["17_OTHER DEPOSITS"],
                                                                      x["18_NHTM_VN"],
                                                                      x["19_BANKS_ABROAD"],
                                                                      x["20_CHEQUES_ITEMS_FOR_CLEARING"],
                                                                      x["21_INTERBANK_LOANS"],
                                                                      x["22_TREASURY_BILLS"],
                                                                      x["23_OTHER_GOV_SECURITIES"],
                                                                      x["24_FOREIGN_CURRENCY"],
                                                                      x["25_COMMERCIAL_BILLS"],
                                                                      x["26_PROMISSORY_NOTES"]), axis=1)
dfX_03['XX_MLA'] = dfX_03.apply(lambda x: (100 * x['XX_TOTAL_LIQUID_ASSET']/x['XX_TOTAL_LIQUID_LIAB']), axis = 1)





# In[49]:


dfX_03.head()


# #### Làm sạch dữ liệu

# ##### Xác nhận sự hiện diện của các ngày duy nhất bắt buộc


# In[50]:


dfX_03.REPORTINGDATE.unique()


# In[51]:


#đảm bảo kiểu dữ liệu ngày, xuất và nhập bằng cách phân tích và lưu ngày ở định dạng ngày
dfX_03.to_csv(config.file5_III)
dfX_04 = pd.read_csv(config.file5_III, parse_dates=["REPORTINGDATE"])
unnamedCols2 = [col for col in dfX_04.columns if 'Unnamed' in str(col)]
dfX_04.drop(columns=unnamedCols2, inplace=True)


# ##### Đảm bảo kiểu dữ liệu thích hợp cho Số và Dữ liệu


# In[52]:


#ensured all numeric data have appropriate type float64, date type has appropriate datetime64[ns], and institution code has appropriate type object
dfX_04.info()


# In[53]:


#
#dfX_04.set_index('REPORTINGDATE1').resample('W').interpolate()
dfX_04


# ##### Kiểm tra dataframe để phát hiện các biến null


# In[54]:


# đã kiểm tra sự hiện diện của các biến null trong dữ liệu
dfX_04.info()


# In[55]:


# displayed sample data
dfX_04.head(2)


# ##### Xác nhận kích thước dữ liệu so với dự kiến


# In[56]:


# checked shape of data interms of number of rows and columns
dfX_04.shape  #(31589, 32)
dfX_04


# ##### Thêm các ngày còn thiếu để nội suy hoặc ngoại suy giá trị sau này


# In[57]:


#Thêm tất cả các mã ngân hàng và ngày báo cáo hàng tuần còn thiếu, cùng với các cột trống khác để nội suy hoặc ngoại suy sau này
instCodes = list(dfX_04['INSTITUTIONCODE'].unique())

dt = pd.date_range("15-01-2010","31-12-2021",freq='W-FRI')   #get dates of fridays using date range

idx = pd.DatetimeIndex(dt)

dfX_05 = pd.DataFrame()

for i in range(len(instCodes)):
  dfX_05_tmp = dfX_04[(dfX_04['INSTITUTIONCODE']==instCodes[i])]
  dfX_05_tmp.set_index('REPORTINGDATE', inplace=True)
  dfX_05 = dfX_05_tmp.reindex(idx)  #add additional rows with dates that include missing fridays but with null columns 
  dfX_05 = pd.concat([dfX_05,dfX_05_tmp], axis = 0)   #concatenate data from all institutions

dfX_05.head(100)  #(625, 32)


# In[58]:


dfX_05_tmp = dfX_04[(dfX_04['INSTITUTIONCODE']=='A5015')]
dfX_05_tmp.set_index('REPORTINGDATE', inplace=True)
dfX_05_tmp.reindex(idx).shape  #add additional rows with dates that include missing fridays but with null columns 


# In[59]:


dfX_05


# ##### Điền các giá trị dữ liệu bị thiếu bằng nội suy Cubic


# In[60]:


#thay thế dữ liệu bị thiếu bằng nội suy, phương pháp=cubic
dt = pd.date_range("15-01-2010","31-12-2021",freq='W-FRI')
#dt = pd.date_range(dfX_04.index[0], dfX_04.index[-1],freq='W-FRI' )
idx = pd.DatetimeIndex(dt)
dfX_05_tmp = dfX_04[(dfX_04['INSTITUTIONCODE']=='A5015')]    
dfX_05_tmp.set_index('REPORTINGDATE', inplace=True)
dfX_05_tmp = dfX_05_tmp.reindex(idx)
dfX_05_tmp['13_CASH'].interpolate(method='cubic', inplace=True)
dfX_05_tmp['14_CURRENT_ACC'].interpolate(method='cubic', inplace=True)
dfX_05_tmp['15_SMR_ACC'].interpolate(method='cubic', inplace=True)
dfX_05_tmp['16_FOREIGN CURRENCY'].interpolate(method='cubic', inplace=True)
dfX_05_tmp['17_OTHER DEPOSITS'].interpolate(method='cubic', inplace=True)
dfX_05_tmp['18_NHTM_VN'].interpolate(method='cubic', inplace=True)
dfX_05_tmp['19_BANKS_ABROAD'].interpolate(method='cubic', inplace=True)
dfX_05_tmp['20_CHEQUES_ITEMS_FOR_CLEARING'].interpolate(method='cubic', inplace=True)
dfX_05_tmp['21_INTERBANK_LOANS'].interpolate(method='cubic', inplace=True)
dfX_05_tmp['22_TREASURY_BILLS'].interpolate(method='cubic', inplace=True)
dfX_05_tmp['23_OTHER_GOV_SECURITIES'].interpolate(method='cubic', inplace=True)
dfX_05_tmp['24_FOREIGN_CURRENCY'].interpolate(method='cubic', inplace=True)
dfX_05_tmp['25_COMMERCIAL_BILLS'].interpolate(method='cubic', inplace=True)
dfX_05_tmp['26_PROMISSORY_NOTES'].interpolate(method='cubic', inplace=True)
dfX_05_tmp['XX_CUSTOMER_DEPOSITS'].interpolate(method='cubic', inplace=True)
dfX_05_tmp['XX_TOTAL_LIQUID_ASSET'].interpolate(method='cubic', inplace=True)
dfX_05_tmp['XX_NHNN_BALANCE'].interpolate(method='cubic', inplace=True)
dfX_05_tmp['XX_BAL_IN_OTHER_BANKS'].interpolate(method='cubic', inplace=True)
dfX_05_tmp['XX_MLA'].interpolate(method='cubic', inplace=True)


# In[61]:


dfX_05_tmp.info()


# #### Khám phá xu hướng Thanh khoản và Tài sản lỏng để xác nhận tính hợp lệ của dữ liệu so với các kịch bản Thanh khoản thực tế 2010-2021

pass



# #### Nội suy các giá trị bị thiếu bằng nội suy Cubic


# In[62]:


#dfX_05.head()


# In[63]:


#Nội suy dữ liệu trung gian cho từng tổ chức  
#Lưu ý tùy chỉnh idx trong thời gian có sẵn dữ liệu của tổ chức  
#nội suy các giá trị bị thiếu bằng phương pháp cubic

dfX_05 = pd.DataFrame()
for i in range(len(instCodes)):
  maskx= (dfX_03['INSTITUTIONCODE']==instCodes[i])
  dt = pd.date_range(dfX_03[maskx]['REPORTINGDATE'].min(),dfX_03[maskx]['REPORTINGDATE'].max(),freq='W-FRI')
  idx = pd.DatetimeIndex(dt)
  dfX_05_tmp = dfX_04[(dfX_04['INSTITUTIONCODE']==instCodes[i])]     
  dfX_05_tmp.set_index('REPORTINGDATE', inplace=True)
  dfX_05_tmp = dfX_05_tmp.reindex(idx)
  dfX_05_tmp['INSTITUTIONCODE']=dfX_05_tmp['INSTITUTIONCODE'].apply(lambda x: x  if x==instCodes[i] else instCodes[i])
  dfX_05_tmp['01_CURR_ACC'].interpolate(method='cubic', inplace=True)
  dfX_05_tmp['02_TIME_DEPOSIT'].interpolate(method='cubic', inplace=True)
  dfX_05_tmp['03_SAVINGS'].interpolate(method='cubic', inplace=True)
  dfX_05_tmp['04_OTHER_DEPOSITS'].interpolate(method='cubic', inplace=True)
  dfX_05_tmp['05_BANKS_DEPOSITS'].interpolate(method='cubic', inplace=True)
  dfX_05_tmp['06_BORROWING_FROM_PUBLIC'].interpolate(method='cubic', inplace=True)
  dfX_05_tmp['07_INTERBANKS_LOAN_PAYABLE'].interpolate(method='cubic', inplace=True)
  dfX_05_tmp['08_CHEQUES_ISSUED'].interpolate(method='cubic', inplace=True)
  dfX_05_tmp['09_PAY_ORDERS'].interpolate(method='cubic', inplace=True)
  dfX_05_tmp['10_FOREIGN_DEPOSITS_AND_BORROWINGS'].interpolate(method='cubic', inplace=True)
  dfX_05_tmp['11_OFF_BALSHEET_COMMITMENTS'].interpolate(method='cubic', inplace=True)
  dfX_05_tmp['12_OTHER_LIABILITIES'].interpolate(method='cubic', inplace=True)
  dfX_05_tmp['13_CASH'].interpolate(method='cubic', inplace=True)
  dfX_05_tmp['14_CURRENT_ACC'].interpolate(method='cubic', inplace=True)
  dfX_05_tmp['15_SMR_ACC'].interpolate(method='cubic', inplace=True)
  dfX_05_tmp['16_FOREIGN CURRENCY'].interpolate(method='cubic', inplace=True)
  dfX_05_tmp['17_OTHER DEPOSITS'].interpolate(method='cubic', inplace=True)
  dfX_05_tmp['18_NHTM_VN'].interpolate(method='cubic', inplace=True)
  dfX_05_tmp['19_BANKS_ABROAD'].interpolate(method='cubic', inplace=True)
  dfX_05_tmp['20_CHEQUES_ITEMS_FOR_CLEARING'].interpolate(method='cubic', inplace=True)
  dfX_05_tmp['21_INTERBANK_LOANS'].interpolate(method='cubic', inplace=True)
  dfX_05_tmp['22_TREASURY_BILLS'].interpolate(method='cubic', inplace=True)
  dfX_05_tmp['23_OTHER_GOV_SECURITIES'].interpolate(method='cubic', inplace=True)
  dfX_05_tmp['24_FOREIGN_CURRENCY'].interpolate(method='cubic', inplace=True)
  dfX_05_tmp['25_COMMERCIAL_BILLS'].interpolate(method='cubic', inplace=True)
  dfX_05_tmp['26_PROMISSORY_NOTES'].interpolate(method='cubic', inplace=True)
  dfX_05_tmp['XX_CUSTOMER_DEPOSITS'].interpolate(method='cubic', inplace=True)
  dfX_05_tmp['XX_TOTAL_LIQUID_ASSET'].interpolate(method='cubic', inplace=True)
  dfX_05_tmp['XX_NHNN_BALANCE'].interpolate(method='cubic', inplace=True)
  dfX_05_tmp['XX_BAL_IN_OTHER_BANKS'].interpolate(method='cubic', inplace=True)
  dfX_05_tmp['XX_MLA'].interpolate(method='cubic', inplace=True)
  x = dfX_05_tmp.isna().any().sum()
  if x > 0:
    print("{}:{}".format(x,instCodes[i]))
    print(dfX_05_tmp.info())
  dfX_05_tmp.reset_index(inplace=True)
  dfX_05_tmp.rename(columns={'index':'REPORTINGDATE'}, inplace=True)
  #dfX_05_tmp2=dfX_05_tmp.index_reset()
  dfX_05 = pd.concat([dfX_05, dfX_05_tmp], axis=0)


# In[64]:


#kiểm tra kích thước của bộ dữ liệu kết quả
dfX_05.shape  #(31621, 32)


# In[65]:


#kiểm tra kích thước của các ngân hàng riêng lẻ với các năm cấp phép khác nhau, ví dụ B5919 (năm 2018) có 200+ bản ghi, B5015/B5115 (trước 2010) có 650 bản ghi
dfX_05[dfX_05['INSTITUTIONCODE']=='B5115'].shape


# In[66]:


dfX_05.info()   #kiểm tra sự tồn tại của các biến null và kiểu dữ liệu trong bộ dữ liệu


# In[67]:


dfX_05[dfX_05['INSTITUTIONCODE']=='B5015'].tail(100)


# In[68]:


#Dán nhãn biến: Đã thực hiện trong quá trình ẩn danh   
dfX_05.to_csv(config.file5_II)
dfX_06 = pd.read_csv(config.file5_II, parse_dates=["REPORTINGDATE"])
unnamedCols2 = [col for col in dfX_06.columns if 'Unnamed' in str(col)]
dfX_06.drop(columns=unnamedCols2, inplace=True)

banks = pd.read_csv(config.file6)
unnamedCols2 = [col for col in banks.columns if 'Unnamed' in str(col)]
banks.drop(columns=unnamedCols2, inplace=True)


# In[69]:


def encode(initialCode):
  mask =  banks['INSTITUTIONCODE']==initialCode
  return banks[mask]['INSTITUTIONCODE2'].values[0]



# In[70]:


#
banks[['INSTITUTIONCODE','INSTITUTIONCODE2']]


# In[71]:


# lưu 
dfX_06.to_csv(config.file7)
dfX_07 = pd.read_csv(config.file7, parse_dates=["REPORTINGDATE"])
unnamedCols2 = [col for col in dfX_07.columns if 'Unnamed' in str(col)]
dfX_07.drop(columns=unnamedCols2, inplace=True)


# In[72]:


dfX_07.head(3)


# #### Building Monthly Dataset and Interpolation into Weekly Dataset


# In[73]:


#nội suy các cột bị thiếu từ dữ liệu hàng tháng
# dfX_monthly = pd.read_csv(dataWbook,parse_dates=["BSH_REPORTINGDATE"])
# unnamedCols2 = [col for col in dfX_monthly.columns if 'Unnamed' in str(col)]
# dfX_monthly.drop(columns=unnamedCols2, inplace=True)
# dfX_monthly.shape

with warnings.catch_warnings():
    warnings.simplefilter("ignore")

    # nội suy các cột bị thiếu từ dữ liệu hàng tháng
    dfX_monthly = pd.read_csv(config.dataWbook, parse_dates=["BSH_REPORTINGDATE"])
    unnamedCols2 = [col for col in dfX_monthly.columns if 'Unnamed' in str(col)]
    dfX_monthly.drop(columns=unnamedCols2, inplace=True)

# Warnings are suppressed within the context manager
dfX_monthly.shape


# In[74]:


#dfX_monthly.columns
[col for col in dfX_monthly.columns if 'MLA' in str(col)]


# In[75]:


#
dfX_monthly.head(2)


# In[76]:


#Nội suy sang hàng tuần
#maskx= (dfX_03['INSTITUTIONCODE']=='B5919')
#dt = pd.date_range("15-01-2010","31-12-2021",freq='W-FRI')
dt = pd.date_range(dfX_03['REPORTINGDATE'].min(),dfX_03['REPORTINGDATE'].max(),freq='W-FRI')
#dt1 = pd.date_range("15-01-2010","31-12-2021",freq='M')
dt1 = pd.date_range(dfX_03['REPORTINGDATE'].min(),dfX_03['REPORTINGDATE'].max(),freq='M')
arr_dt = np.array(dt)
arr_dt1 = np.array(dt1)
dt_combined = np.append(dt, dt1)
dt_combined = np.sort(dt_combined)


# In[77]:


#
dt_combined


# In[78]:


#
#dfX_03[maskx]['REPORTINGDATE']



# #### Tạo các ngày còn thiếu của dữ liệu hàng tháng, thêm các ngày hàng tuần và nội suy dữ liệu còn thiếu cho tất cả các ngân hàng


# In[79]:


#2.2 Lọc các cột
#  Tạo các ngày còn thiếu của dữ liệu hàng tháng, thêm các ngày hàng tuần và nội suy dữ liệu còn thiếu
#instCodes2A = list(dfX_monthly['INSTITUTIONCODE'].unique())
instCodes2A = list(banks['INSTITUTIONCODE'].values)
instCodes2B = list(banks['INSTITUTIONCODE2'].values)

dfX_monthly2 = dfX_monthly[['BSH_REPORTINGDATE','INSTITUTIONCODE','F077_ASSETS_TOTAL','F125_LIAB_TOTAL','EWAQ_GrossLoans','EWAQ_Capital',
                            'EWAQ_NPL','EWAQ_NPLsNetOfProvisions','EWAQ_NPLsNetOfProvisions2CoreCapital','INF','LR','DR','IBCM','GDP','EWL_LIQUIDITY RATING','MLA','MLA_CLASS']].copy()
dfX_monthly2.rename(columns={'BSH_REPORTINGDATE':'REPORTINGDATE'}, inplace=True)
idx = pd.DatetimeIndex(dt_combined)

#dfX_monthly_tmp = dfX_monthly2[(dfX_monthly2['INSTITUTIONCODE']=='B5919')]
#dt = pd.date_range(dfX_monthly2['REPORTINGDATE'].min(),dfX_monthly2['REPORTINGDATE'].max(),freq='W-FRI')
#dfX_monthly_tmp.set_index('REPORTINGDATE', inplace=True)

dfX_monthly_01 = pd.DataFrame()
num_rows = 0
for i in range(len(instCodes2A)):
    dfX_monthly_tmp = dfX_monthly2[((dfX_monthly2['INSTITUTIONCODE']==instCodes2A[i]) | (dfX_monthly2['INSTITUTIONCODE']==instCodes2B[i]))]
    if dfX_monthly_tmp.empty:
        continue
    dt = pd.date_range(dfX_monthly_tmp['REPORTINGDATE'].min(),dfX_monthly_tmp['REPORTINGDATE'].max(),freq='W-FRI')
    dt1 = pd.date_range(dfX_monthly_tmp['REPORTINGDATE'].min(),dfX_monthly_tmp['REPORTINGDATE'].max(),freq='M')

    dfX_monthly_tmp.set_index('REPORTINGDATE', inplace=True)
    #masky= (dfX_monthly2['INSTITUTIONCODE']==instCodes[i])
    arr_dt = np.array(dt)
    arr_dt1 = np.array(dt1)
    dt_combined = np.append(dt, dt1)
    dt_combined = np.sort(dt_combined)
    idx = pd.DatetimeIndex(dt_combined)
    dfX_monthly_tmp2 = dfX_monthly_tmp.reindex(idx)    
    dfX_monthly_tmp2.reset_index(inplace=True)
    dfX_monthly_tmp2.rename(columns={'index':'REPORTINGDATE'}, inplace=True)
    #['INSTITUTIONCODE'] = dfX_monthly_tmp2['INSTITUTIONCODE'].apply(lambda x: encodeBankNames(x))  #already encoded    
    dfX_monthly_tmp2['INSTITUTIONCODE'] = dfX_monthly_tmp2['INSTITUTIONCODE'].apply(lambda x: x  if x==instCodes2B[i] else instCodes2B[i])       
    dfX_monthly_tmp2['F077_ASSETS_TOTAL'].interpolate(method='cubic', inplace=True)
    dfX_monthly_tmp2['F125_LIAB_TOTAL'].interpolate(method='cubic', inplace=True)
    dfX_monthly_tmp2['EWAQ_GrossLoans'].interpolate(method='cubic', inplace=True)
    dfX_monthly_tmp2['EWAQ_Capital'].interpolate(method='cubic', inplace=True)
    dfX_monthly_tmp2['EWAQ_NPL'].interpolate(method='cubic', inplace=True)
    dfX_monthly_tmp2['EWAQ_NPLsNetOfProvisions'].interpolate(method='cubic', inplace=True)
    dfX_monthly_tmp2['EWAQ_NPLsNetOfProvisions2CoreCapital'].interpolate(method='cubic', inplace=True)
    dfX_monthly_tmp2['INF'].interpolate(method='cubic', inplace=True)
    dfX_monthly_tmp2['LR'].interpolate(method='cubic', inplace=True)
    dfX_monthly_tmp2['DR'].interpolate(method='cubic', inplace=True)
    dfX_monthly_tmp2['IBCM'].interpolate(method='cubic', inplace=True)
    dfX_monthly_tmp2['GDP'].interpolate(method='cubic', inplace=True)
    dfX_monthly_tmp2['MLA'].interpolate(method='cubic', inplace=True)
    dfX_monthly_tmp2['EWL_LIQUIDITY RATING'].interpolate(method='cubic', inplace=True) 
    #print("code is {}, shape is {}".format(instCodes2A[i] + " " + instCodes2B[i], dfX_monthly_tmp2.shape))   
    num_rows = num_rows +  dfX_monthly_tmp2.shape[0]
    dfX_monthly_01 = pd.concat([dfX_monthly_01, dfX_monthly_tmp2], axis=0)



# In[80]:


#
num_rows #24945


# In[81]:


#
dfX_monthly_01['INSTITUTIONCODE'].unique()


# In[82]:


#
#interpolate.interp1d(x, y, fill_value='extrapolate')
dfX_monthly_01.columns


# In[83]:


#
dfX_monthly_01[(dfX_monthly_01['INSTITUTIONCODE']=='B5919')].head(5)


# In[84]:


# !pip install IO


# In[85]:


#
dfX_monthly_02 = dfX_monthly_01.copy()
dfX_monthly_02


# #### Extrapolation of values that are outside the range


# In[86]:


#2.4 lập chỉ mục 
# Tạm thời xóa ngày và lập chỉ mục số
#source:https://itecnote.com/tecnote/python-extrapolate-pandas-dataframe/
# df = dfX_monthly_01[['F077_ASSETS_TOTAL',
#        'F125_LIAB_TOTAL', 'EWAQ_GrossLoans', 'EWAQ_Capital', 'EWAQ_NPL',
#        'EWAQ_NPLsNetOfProvisions', 'EWAQ_NPLsNetOfProvisions2CoreCapital',
#        'LR', 'DR', 'IBCM', 'GDP','INF', 'EWL_LIQUIDITY RATING','MLA']].copy() 
# di = df.index
# df = df.reset_index().drop('index', 1)


df = dfX_monthly_01[['F077_ASSETS_TOTAL',
       'F125_LIAB_TOTAL', 'EWAQ_GrossLoans', 'EWAQ_Capital', 'EWAQ_NPL',
       'EWAQ_NPLsNetOfProvisions', 'EWAQ_NPLsNetOfProvisions2CoreCapital',
       'LR', 'DR', 'IBCM', 'GDP','INF', 'EWL_LIQUIDITY RATING','MLA']].copy() 
di = df.index
df = df.reset_index(drop=True)


# In[87]:


#
#from scipy.optimize import curve_fit
# Hàm khớp đường cong với dữ liệu
def func(x, a, b, c, d):
    return a * (x ** 3) + b * (x ** 2) + c * x + d

# Dự đoán tham số ban đầu, chỉ để khởi động tối ưu hóa
guess = (0.5, 0.5, 0.5, 0.5)
fit_df = df.dropna()
# Nơi lưu trữ các tham số hàm cho mỗi cột
col_params = {}

# Khớp đường cong cho mỗi cột
for col in fit_df.columns:
    # Lấy x & y
    x = fit_df.index.astype(float).values
    y = fit_df[col].values
    # Khớp đường cong cột và lấy các tham số đường cong
    params = curve_fit(func, x, y, guess)
    # Lưu trữ các tham số đã tối ưu hóa
    col_params[col] = params[0]

# Ngoại suy mỗi cột
for col in df.columns:
    # Lấy các giá trị chỉ mục cho NaNs trong cột
    x = df[pd.isnull(df[col])].index.astype(float).values
    # Ngoại suy các điểm đó với hàm đã khớp
    df[col][x] = func(x, *col_params[col])


# In[88]:


#68
# Đặt lại chỉ mục ngày
df.index = di



# In[89]:


#69
df.info()


# In[90]:


#70
#thông tin và kiểm tra các biến null
dfX_monthly_03 = df.copy()
dfX_monthly_03[['REPORTINGDATE','INSTITUTIONCODE']]=dfX_monthly_01[['REPORTINGDATE','INSTITUTIONCODE']]


# In[91]:


#
#2.5 các giá trị ngoại suy
dfX_monthly_03 = dfX_monthly_03[['REPORTINGDATE','INSTITUTIONCODE','F077_ASSETS_TOTAL',
       'F125_LIAB_TOTAL', 'EWAQ_GrossLoans', 'EWAQ_Capital', 'EWAQ_NPL',
       'EWAQ_NPLsNetOfProvisions', 'EWAQ_NPLsNetOfProvisions2CoreCapital',
       'LR', 'DR', 'IBCM', 'GDP', 'INF','EWL_LIQUIDITY RATING','MLA']]


# In[92]:


#
#kiểm tra xem các giá trị ngoại suy có giá trị null không
dfX_monthly_03.info()


# In[93]:


#73
#đã nội suy và ngoại suy
dfX_monthly_03.to_csv(config.file7i)


# #### Nối dữ liệu Hàng tuần với Hàng tháng theo định dạng Hàng tuần


# In[94]:


dfX_08 = pd.merge(dfX_07, dfX_monthly_03, how="left", on=["REPORTINGDATE","INSTITUTIONCODE"])


# In[95]:


#kiểm tra các cột có NAN
column_with_nan = dfX_08.columns[dfX_08.isnull().any()]
for column in column_with_nan:
    print(column, dfX_08[column].isnull().sum())


# In[96]:


#Xuất dữ liệu với các biến null để phân tích
dfX_08[dfX_08.isnull().any(axis=1)].to_csv(config.null_empty_for_analysis)


# #### Phân tích dữ liệu khám phá (EDA) cho các ngân hàng mẫu


# In[97]:


#79
maskz = (dfX_08['INSTITUTIONCODE'] == 'B5015') 
dfX_08[maskz].shape  #(645, 44)


# In[98]:


# Lọc ngân hàng cứng đã bị loại bỏ để phân tích động
dfX_08_4banks = dfX_08.dropna()


# In[99]:


#85
#dfX_08_4banks.isna().sum()
dfX_08_4banks['EWL_LIQUIDITY RATING'].unique()


# In[100]:


#86
dfX_08_4banks.info()


# In[101]:


#87
dfX_09 = dfX_08.dropna()


# In[102]:


#88
#kiểm tra xem các giá trị MLA từ hàng tuần (tính toán) và hàng tháng (nội suy) có gần nhau không
dfX_09[['XX_MLA','MLA']]


# In[103]:


#89
dfX_09['EWL_LIQUIDITY RATING'] = dfX_09['EWL_LIQUIDITY RATING'].apply(lambda x: int(x))


# In[104]:


#90
dfX_09['EWL_LIQUIDITY RATING'].unique()


# In[105]:


#91
dfX_09['EWL_LIQUIDITY RATING'].shape #(20903,)


# In[106]:


#92
#dfX_08 = pd.merge(dfX_07, dfX_monthly_03, how="left", on=["REPORTINGDATE","INSTITUTIONCODE"])
#dfX_monthly_01[["REPORTINGDATE","INSTITUTIONCODE"]]


# In[107]:


#93
#dfX_08.shape  #(38750, 44)
#dfX_07.shape  #(38750, 44)
#dfX_monthly_01.shape #(29222, 14)


# #### Phân loại các ngân hàng trong các Lớp MLA về Xếp hạng Rủi ro Thanh khoản 1 đến 5 theo Sổ tay Giám sát Ngân hàng


# In[108]:


#94
#chuyển đổi XX_MLA thành các lớp 
mlaValue = 0
def getMlaClass(mlaValue):
    mlaClass = 1
    if mlaValue > 40:
        mlaClass = 1
    elif  ((mlaValue >  30) and (mlaValue <=  40)):
        mlaClass = 2
    elif  ((mlaValue >  20) and (mlaValue <=  30)):
        mlaClass = 3
    elif  ((mlaValue >  15) and (mlaValue <=  20)):
        mlaClass = 4
    elif  (mlaValue <=  15):
        mlaClass = 5
    #elif  (mlaValue <=  0.20):
    #  mlaClass = 4
    return mlaClass

dfX_09['MLA_CLASS2'] = dfX_09['MLA'].apply(lambda x: getMlaClass(x))
dfX_09['XX_MLA_CLASS2'] = dfX_09['XX_MLA'].apply(lambda x: getMlaClass(x))


# In[109]:


dfX_09.head()


# In[110]:


dfX_09['MLA_CLASS2'].unique()


# In[111]:


dfX_09['XX_MLA_CLASS2'].unique()


# In[112]:


dfX_09['MLA_CLASS2'].value_counts()


# In[113]:


dfX_09['XX_MLA_CLASS2'].value_counts()


# #### Phân phối Rủi ro Thanh khoản - Dưới 20% cho thấy Rủi ro Thanh khoản Cao 


# In[114]:


dfX_09[['MLA']][(dfX_09['MLA']>= 0) & (dfX_09['MLA']<= 100)].hist()
plt.title('MLA -Interpolated')
plt.ylabel('Observations in Submitted Returns')
plt.xlabel('MLA Score')
plt.plot()


# In[115]:


dfX_09[['XX_MLA']][(dfX_09['XX_MLA']>= 0) & (dfX_09['XX_MLA']<= 100)].hist()
plt.title('MLA -Computed')
plt.ylabel('Observations in Submitted Returns')
plt.xlabel('MLA Score')
plt.plot()


# In[116]:


def confusion_matrix(df: pd.DataFrame, col1: str, col2: str):
    """
    Given a dataframe with at least
    two categorical columns, create a 
    confusion matrix of the count of the columns
    cross-counts

    use like:

    >>> confusion_matrix(test_df, 'actual_label', 'predicted_label')
    """
    return (
            df
            .groupby([col1, col2])
            .size()
            .unstack(fill_value=0)
            )


# In[117]:


confusion_matrix(dfX_09, 'XX_MLA_CLASS2', 'MLA_CLASS2')
#two series of calculated and interpolated MLA are close


# #### Xuất Bộ dữ liệu kết quả dưới dạng Bộ dữ liệu đề xuất trong data\final\proposed_dataset_27122025.csv


# In[118]:


#xác nhận kích thước dữ liệu mong đợi
dfX_09.shape


# In[119]:


dfX_09.columns


# In[120]:


dfX_09.head()


# In[121]:


#Xuất ra tệp để sử dụng trong phân tích nhân tố 
dfX_09.to_csv(config.weekly_dataset)


# In[ ]:





