
import pandas as pd


data = pd.read_csv("data/raw/Telco-Customer-Churn.csv")


print("\nFIRST FIVE CUSTOMER RECORDS")
print(data.head())


print("\nDATASET SHAPE")
print(data.shape)

print("\nDATASET INFORMATION")
data.info()


print("\nMISSING VALUES")
print(data.isnull().sum())


print("\nDUPLICATE RECORDS")
print(data.duplicated().sum())


print("\nSTATISTICAL SUMMARY")
print(data.describe())


print("\nTOTAL CHARGES DATA TYPE")
print(data["TotalCharges"].dtype)

print("\nTOTAL CHARGES NON-NUMERIC VALUES")
numeric_charges = pd.to_numeric(
    data["TotalCharges"],
    errors="coerce"
)

print("Values that could not be converted:",
      numeric_charges.isna().sum())

print("\nEXAMPLES OF NON-NUMERIC VALUES")
print(data.loc[numeric_charges.isna(), "TotalCharges"])

print("\nCUSTOMERS WITH BLANK TOTAL CHARGES")

print(
    data.loc[
        numeric_charges.isna(),
        ["customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]
    ]
)



data["TotalCharges"] = data["TotalCharges"].str.strip()


data["TotalCharges"] = pd.to_numeric(
    data["TotalCharges"],
    errors="coerce"
)


data["TotalCharges"] = data["TotalCharges"].fillna(0)


print("\nTOTAL CHARGES AFTER CLEANING")
print("Data type:", data["TotalCharges"].dtype)

print("Missing values:",
      data["TotalCharges"].isnull().sum())

print("Total customer records:", len(data))