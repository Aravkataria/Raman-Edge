import pandas as pd
from scipy.stats import binomtest

df = pd.read_csv('results/int8_firmware_parity_held_out.csv')
print(f"Total samples: {len(df)}")

onnx_correct = df['ONNX_Correct'].values
int8_correct = df['INT8_Correct'].values

a = int(((onnx_correct == True) & (int8_correct == True)).sum())
b = int(((onnx_correct == False) & (int8_correct == False)).sum())
c = int(((onnx_correct == True) & (int8_correct == False)).sum())
d = int(((onnx_correct == False) & (int8_correct == True)).sum())

print("\n=== CONTINGENCY TABLE ===")
print(f"Both Correct       (a) = {a}")
print(f"Both Incorrect     (b) = {b}")
print(f"ONNX Only Correct  (c) = {c}")
print(f"INT8 Only Correct  (d) = {d}")
print(f"Sum (a + b + c + d)     = {a + b + c + d}")

print("\n=== OVERALL ACCURACIES ===")
print(f"ONNX Correct: {onnx_correct.sum()}/150 = {onnx_correct.sum()/150*100:.2f}%")
print(f"INT8 Correct: {int8_correct.sum()}/150 = {int8_correct.sum()/150*100:.2f}%")

print("\n=== PREDICTION AGREEMENT ===")
agreements = (df['ONNX_Pred_ID'] == df['INT8_Pred_ID']).sum()
print(f"Agreements: {agreements}/150 = {agreements/150*100:.2f}%")
disagreements = df[df['Agreement'] == False]
print(f"Disagreements: {len(disagreements)}")
print("\nDisagreement details:")
for _, row in disagreements.iterrows():
    print(f"  Sample {row['Sample_Index']}: True={row['True_Mineral']}, ONNX={row['ONNX_Pred_Mineral']} (correct={row['ONNX_Correct']}), INT8={row['INT8_Pred_Mineral']} (correct={row['INT8_Correct']})")

# McNemar Exact Test
n_discordant = c + d
res = binomtest(k=min(c, d), n=n_discordant, p=0.5, alternative='two-sided')
print(f"\n=== MCNEMAR TEST STATISTIC ===")
print(f"Discordant pairs (c, d): ({c}, {d}), Total discordant = {n_discordant}")
print(f"Exact Binomial two-sided p-value: {res.pvalue:.4f}")
