import pandas as pd
import matplotlib.pyplot as plt


data = pd.read_csv("data/raw/Telco-Customer-Churn.csv")


data["TotalCharges"] = pd.to_numeric(
    data["TotalCharges"].astype(str).str.strip(),
    errors="coerce"
).fillna(0)


churn_counts = data["Churn"].value_counts()

print("\nCUSTOMER CHURN DISTRIBUTION")
print(churn_counts)


churn_percentages = data["Churn"].value_counts(normalize=True) * 100

print("\nCUSTOMER CHURN PERCENTAGES")
print(churn_percentages.round(2))


plt.figure(figsize=(8, 6))

plt.pie(
    churn_counts,
    labels=churn_counts.index,
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Customer Churn Distribution")
plt.axis("equal")

plt.savefig("docs/customer_churn_distribution.png")

plt.show()


contract_churn = pd.crosstab(
    data["Contract"],
    data["Churn"]
)

print("\nCUSTOMER CHURN BY CONTRACT TYPE")
print(contract_churn)


contract_churn = pd.crosstab(
    data["Contract"],
    data["Churn"]
)

print("\nCUSTOMER CHURN BY CONTRACT TYPE")
print(contract_churn)


contract_churn = pd.crosstab(
    data["Contract"],
    data["Churn"]
)

print("\nCUSTOMER CHURN BY CONTRACT TYPE")
print(contract_churn)


contract_churn_percentage = (
    pd.crosstab(data["Contract"], data["Churn"], normalize="index")
    * 100
)

print("\nCHURN PERCENTAGE BY CONTRACT TYPE")
print(contract_churn_percentage.round(2))


contract_churn_percentage["Yes"].plot(
    kind="bar",
    figsize=(9, 6)
)

plt.title("Customer Churn Rate by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Churn Rate (%)")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("docs/churn_by_contract.png")

plt.show()


tenure_analysis = data.groupby("Churn")["tenure"].mean()

print("\nAVERAGE CUSTOMER TENURE BY CHURN STATUS")
print(tenure_analysis.round(2))


tenure_analysis.plot(
    kind="bar",
    figsize=(8, 5)
)

plt.title("Average Customer Tenure by Churn Status")
plt.xlabel("Churn Status")
plt.ylabel("Average Tenure (Months)")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("docs/average_tenure_by_churn.png")

plt.show()


charges_analysis = data.groupby("Churn")["MonthlyCharges"].mean()

print("\nAVERAGE MONTHLY CHARGES BY CHURN STATUS")
print(charges_analysis.round(2))


charges_analysis.plot(
    kind="bar",
    figsize=(8, 5)
)

plt.title("Average Monthly Charges by Churn Status")
plt.xlabel("Churn Status")
plt.ylabel("Average Monthly Charges")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("docs/monthly_charges_by_churn.png")

plt.show()


payment_churn = pd.crosstab(
    data["PaymentMethod"],
    data["Churn"],
    normalize="index"
) * 100

print("\nCHURN PERCENTAGE BY PAYMENT METHOD")
print(payment_churn.round(2))


payment_churn["Yes"].plot(
    kind="bar",
    figsize=(9, 6)
)

plt.title("Customer Churn Rate by Payment Method")
plt.xlabel("Payment Method")
plt.ylabel("Churn Rate (%)")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()

plt.savefig("docs/churn_by_payment_method.png")
plt.show()


internet_churn = pd.crosstab(
    data["InternetService"],
    data["Churn"],
    normalize="index"
) * 100

print("\nCHURN PERCENTAGE BY INTERNET SERVICE")
print(internet_churn.round(2))

internet_churn["Yes"].plot(
    kind="bar",
    figsize=(9, 6)
)

plt.title("Customer Churn Rate by Internet Service")
plt.xlabel("Internet Service")
plt.ylabel("Churn Rate (%)")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("docs/churn_by_internet_service.png")
plt.show()


data["TenureGroup"] = pd.cut(
    data["tenure"],
    bins=[-1, 12, 24, 48, 60, float("inf")],
    labels=[
        "0-12 months",
        "13-24 months",
        "25-48 months",
        "49-60 months",
        "Over 60 months"
    ]
)



tenure_churn = pd.crosstab(
    data["TenureGroup"],
    data["Churn"],
    normalize="index"
) * 100

print("\nCHURN PERCENTAGE BY TENURE GROUP")
print(tenure_churn.round(2))


tenure_churn["Yes"].plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("Customer Churn Rate by Tenure Group")
plt.xlabel("Customer Tenure")
plt.ylabel("Churn Rate (%)")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()

plt.savefig("docs/churn_by_tenure_group.png")
plt.show()