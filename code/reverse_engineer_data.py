import pandas as pd
import numpy as np
import os
import config_unix_filesystem as config
import random
import importlib
importlib.reload(config) # Ensure we get updated paths

def reverse_engineer():
    print("Starting reverse engineering of data from data_set/03...")
    
    # Đường dẫn nguồn mới
    source_input_path = "../data_set/03/input1.csv"
    source_label_path = "../data_set/03/label1.csv"
    
    # Đường dẫn đích
    dest_input_path = config.model_inputs_X
    dest_label_path = config.model_inputs_Y
    
    # Đường dẫn cuối cùng
    final_dataset_path = config.weekly_dataset
    
    # Đầu vào Prog I
    original_data_weekly_path = config.weeklyDataWbook # Long format
    original_data_monthly_path = config.dataWbook # Wide format
    raw_data_path = config.file1 # Wide (Proprocessed)
    
    # 0. Kiểm tra sự tồn tại của nguồn
    if not os.path.exists(source_input_path):
        print(f"Error: {source_input_path} not found.")
        return
    if not os.path.exists(source_label_path):
        print(f"Error: {source_label_path} not found.")
        return

    # 1. Tải đầu vào và nhãn từ nguồn MỚI
    print(f"Loading inputs from {source_input_path}")
    df_in = pd.read_csv(source_input_path)
    df_in = df_in.loc[:, ~df_in.columns.str.contains('^Unnamed')]
    if 'REPORTINGDATE' in df_in.columns:
        df_in['REPORTINGDATE'] = pd.to_datetime(df_in['REPORTINGDATE'], dayfirst=True, errors='coerce')
    
    print(f"Loading labels from {source_label_path}")
    df_lbl = pd.read_csv(source_label_path)
    df_lbl = df_lbl.loc[:, ~df_lbl.columns.str.contains('^Unnamed')]
    
    # 2. Ghi đè các tệp mà Prog 3 sử dụng
    print(f"Overwriting {dest_input_path} with new inputs...")
    df_in.to_csv(dest_input_path, index=False)
    
    print(f"Overwriting {dest_label_path} with new labels...")
    df_lbl.to_csv(dest_label_path, index=False)
    
    # 3. Hợp nhất để mô phỏng
    if len(df_in) != len(df_lbl):
        print("Warning: Input and Label lengths differ. Truncating.")
        min_len = min(len(df_in), len(df_lbl))
        df_in = df_in.iloc[:min_len]
        df_lbl = df_lbl.iloc[:min_len]
        
    df = pd.concat([df_in, df_lbl], axis=1)
    
    # 4. Tái tạo các biến
    print("Reconstructing variables...")
    
    # Đảm bảo điền dummy cho các cột
    required_cols = ['BANKSIZE', 'LIQASSET2TOTALASSET', 'CD_TO_TOTAL_ASSET', 
                     'LIQASSET2DEPOSIT', 'TOTAL_DEPOSITS', 'XX_MLA_CLASS2']
    
    for col in required_cols:
        if col not in df.columns:
            if col == 'BANKSIZE': df[col] = 11.0
            elif col == 'LIQASSET2TOTALASSET': df[col] = 0.4
            elif col == 'CD_TO_TOTAL_ASSET': df[col] = 0.1
            elif col == 'LIQASSET2DEPOSIT': df[col] = 0.5
            elif col == 'TOTAL_DEPOSITS': df[col] = 1000000.0
            elif col == 'XX_MLA_CLASS2': df[col] = 1

    df['F077_ASSETS_TOTAL'] = 10 ** df['BANKSIZE']
    df['XX_TOTAL_LIQUID_ASSET'] = df['LIQASSET2TOTALASSET'] * df['F077_ASSETS_TOTAL']
    df['CORE_DEPOSITS'] = df['CD_TO_TOTAL_ASSET'] * df['F077_ASSETS_TOTAL']
    
    df['temp_denom'] = df['XX_TOTAL_LIQUID_ASSET'] / (df['LIQASSET2DEPOSIT'] + 1e-9)
    df['02_TIME_DEPOSIT'] = (df['temp_denom'] - df['CORE_DEPOSITS']).clip(lower=0)
    df['XX_CUSTOMER_DEPOSITS'] = df['CORE_DEPOSITS'] + df['02_TIME_DEPOSIT']
    df['05_BANKS_DEPOSITS'] = (df['TOTAL_DEPOSITS'] - df['XX_CUSTOMER_DEPOSITS']).clip(lower=0)
    
    def get_target_mla(cls):
        if cls == 1: return random.uniform(41, 60)
        return 50

    df['Target_MLA'] = df['XX_MLA_CLASS2'].apply(get_target_mla)
    df['XX_TOTAL_LIQUID_LIAB'] = 100 * df['XX_TOTAL_LIQUID_ASSET'] / (df['Target_MLA'] + 1e-9)
    df['Residual_Liab'] = df['XX_TOTAL_LIQUID_LIAB'] - df['TOTAL_DEPOSITS']
    df['12_OTHER_LIABILITIES'] = df['Residual_Liab'].clip(lower=0)
    
    df['01_CURR_ACC'] = df['CORE_DEPOSITS'] * 0.5
    df['03_SAVINGS'] = df['CORE_DEPOSITS'] * 0.3
    df['04_OTHER_DEPOSITS'] = df['CORE_DEPOSITS'] * 0.2
    df['13_CASH'] = df['XX_TOTAL_LIQUID_ASSET']
    
    # Zero out others
    cols_to_zero = [
        '06_BORROWING_FROM_PUBLIC', '07_INTERBANKS_LOAN_PAYABLE', '08_CHEQUES_ISSUED', '09_PAY_ORDERS', 
        '10_FOREIGN_DEPOSITS_AND_BORROWINGS', '11_OFF_BALSHEET_COMMITMENTS',
        '14_CURRENT_ACC', '15_SMR_ACC', '16_FOREIGN CURRENCY', '17_OTHER DEPOSITS', '18_NHTM_VN', 
        '19_BANKS_ABROAD', '20_CHEQUES_ITEMS_FOR_CLEARING', '21_INTERBANK_LOANS', '22_TREASURY_BILLS', 
        '23_OTHER_GOV_SECURITIES', '24_FOREIGN_CURRENCY', '25_COMMERCIAL_BILLS', '26_PROMISSORY_NOTES'
    ]
    for c in cols_to_zero:
        df[c] = 0
            
    df['F125_LIAB_TOTAL'] = df['F077_ASSETS_TOTAL']
    df['EWAQ_GrossLoans'] = df['F077_ASSETS_TOTAL'] * 0.5
    df['EWAQ_Capital'] = df['F077_ASSETS_TOTAL'] * 0.1
    # Realistic NPL generation (Optimization)
    # NPL is typically 0.5% to 5% of Gross Loans
    df['EWAQ_NPL'] = df['EWAQ_GrossLoans'] * np.random.uniform(0.005, 0.05, size=len(df))
    
    # Net NPLs (after provisions) are typically lower, e.g., 50-80% of Gross NPL
    df['EWAQ_NPLsNetOfProvisions'] = df['EWAQ_NPL'] * np.random.uniform(0.5, 0.8, size=len(df))
    
    # Ratio to Core Capital
    df['EWAQ_NPLsNetOfProvisions2CoreCapital'] = df['EWAQ_NPLsNetOfProvisions'] / (df['EWAQ_Capital'] + 1e-9)
    
    df['IBCM'] = np.random.randint(0, 10, size=len(df)) # Simulated interbank correlation metric
    
    df['XX_MLA'] = 100 * df['XX_TOTAL_LIQUID_ASSET'] / (
        df['05_BANKS_DEPOSITS'] + df['XX_CUSTOMER_DEPOSITS'] + df['12_OTHER_LIABILITIES'] + 1e-9
    )
    
    # Add dummies
    if 'INF' not in df.columns: df['INF'] = 0.05
    if 'GDP' not in df.columns: df['GDP'] = 5.0
    if 'LR' not in df.columns: df['LR'] = 10.0
    if 'DR' not in df.columns: df['DR'] = 5.0
    if 'MLA' not in df.columns: df['MLA'] = df['XX_MLA']
    if 'EWE_NetInterestIncome' not in df.columns: df['EWE_NetInterestIncome'] = 1000000
    if 'EWL_LIQUIDITY RATING' not in df.columns: df['EWL_LIQUIDITY RATING'] = 1
    
    if 'REPORTINGDATE' not in df.columns:
        df['REPORTINGDATE'] = pd.to_datetime('2025-12-27')
    if 'INSTITUTIONCODE' not in df.columns:
        # Default to first bank in input if missing, or a generic placeholder
        df['INSTITUTIONCODE'] = 'GENERIC_BANK'

    # 5. Create Separate Files
    
    # A) WIDE files:
    # 1. Raw Data (file1)
    print(f"Saving raw weekly data (wide) to {raw_data_path}")
    df.to_csv(raw_data_path, index=False)
    
    # 2. Monthly Data (dataWbook) -> Wide
    print(f"Saving monthly data (wide) to {original_data_monthly_path}")
    df_monthly = df.copy()
    df_monthly['BSH_REPORTINGDATE'] = df_monthly['REPORTINGDATE']
    df_monthly['MLA_CLASS'] = df_monthly['XX_MLA_CLASS2']
    
    req_monthly = ['BSH_REPORTINGDATE','INSTITUTIONCODE','F077_ASSETS_TOTAL','F125_LIAB_TOTAL',
                   'EWAQ_GrossLoans','EWAQ_Capital','EWAQ_NPL','EWAQ_NPLsNetOfProvisions',
                   'EWAQ_NPLsNetOfProvisions2CoreCapital','INF','LR','DR','IBCM','GDP',
                   'EWL_LIQUIDITY RATING','MLA','MLA_CLASS']
    for c in req_monthly:
        if c not in df_monthly.columns:
            df_monthly[c] = 0
            
    df_monthly.to_csv(original_data_monthly_path, index=False)
    
    # B) LONG File:
    # 3. Weekly Data (weeklyDataWbook) -> Long with DESC_NO
    print(f"Saving weekly data (long) to {original_data_weekly_path}")
    
    col_map = {
        '01_CURR_ACC': 1, '02_TIME_DEPOSIT': 2, '03_SAVINGS': 3, '04_OTHER_DEPOSITS': 4,
        '05_BANKS_DEPOSITS': 5, '06_BORROWING_FROM_PUBLIC': 6, '07_INTERBANKS_LOAN_PAYABLE': 7,
        '08_CHEQUES_ISSUED': 8, '09_PAY_ORDERS': 9, '10_FOREIGN_DEPOSITS_AND_BORROWINGS': 10,
        '11_OFF_BALSHEET_COMMITMENTS': 11, '12_OTHER_LIABILITIES': 12, '13_CASH': 13,
        '14_CURRENT_ACC': 14, '15_SMR_ACC': 15, '16_FOREIGN CURRENCY': 16, '17_OTHER DEPOSITS': 17,
        '18_NHTM_VN': 18, '19_BANKS_ABROAD': 19, '20_CHEQUES_ITEMS_FOR_CLEARING': 20,
        '21_INTERBANK_LOANS': 21, '22_TREASURY_BILLS': 22, '23_OTHER_GOV_SECURITIES': 23,
        '24_FOREIGN_CURRENCY': 24, '25_COMMERCIAL_BILLS': 25, '26_PROMISSORY_NOTES': 26
    }
    melt_vars = list(col_map.keys())
    
    # Ensure columns exist in df before melting
    for c in melt_vars:
        if c not in df.columns: df[c] = 0
        
    df_long = pd.melt(df, 
                      id_vars=['REPORTINGDATE', 'INSTITUTIONCODE'], 
                      value_vars=melt_vars,
                      var_name='Variable', 
                      value_name='AMOUNT')
    
    df_long['DESC_NO'] = df_long['Variable'].map(col_map)
    df_long['LIABILITY_AMT'] = np.where(df_long['DESC_NO'] <= 12, df_long['AMOUNT'], 0)
    df_long['ASSET_AMOUNT'] = np.where(df_long['DESC_NO'] > 12, df_long['AMOUNT'], 0)
    
    df_long.to_csv(original_data_weekly_path, index=False)

    # 4. Final Dataset
    print(f"Saving simulated weekly dataset to {final_dataset_path}")
    df.to_csv(final_dataset_path, index=False)
    
    # 6. Create Bank Codes (Force Rewrite with Real Codes)
    bank_codes_path = config.file6
    print(f"Creating bank codes at {bank_codes_path}")
    os.makedirs(os.path.dirname(bank_codes_path), exist_ok=True)
    unique_banks = df['INSTITUTIONCODE'].unique()
    df_banks = pd.DataFrame({'INSTITUTIONCODE': unique_banks, 'INSTITUTIONCODE2': unique_banks})
    df_banks.to_csv(bank_codes_path, index=False)
        
    print("Done!")

if __name__ == "__main__":
    reverse_engineer()
