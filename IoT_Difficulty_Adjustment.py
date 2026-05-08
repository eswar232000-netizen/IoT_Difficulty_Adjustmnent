from web3 import Web3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time
import random
import hashlib

# =========================================================
# ENERGY-AWARE ADAPTIVE DIFFICULTY CONTROL FRAMEWORK
# =========================================================

# ================= CONFIGURATION =================

NODE_URL = "http://127.0.0.1:8545"

TARGET_BLOCK_TIME = 2

alpha_min = 0.1
alpha_max = 0.9

beta = 0.2

ENERGY_SCALE = 1e-3

WINDOW_SIZE = 20

# ================= CONNECT TO ETHEREUM =================

w3 = Web3(Web3.HTTPProvider(NODE_URL))

if not w3.is_connected():
    print("❌ Ethereum connection failed")
    exit()

print("✅ Connected to Ethereum Node")

# ================= LOAD IoT DATASET =================

df_iot = pd.read_csv("Patient_Dataset1.csv")

# Remove completely empty rows
df_iot = df_iot.dropna(how='all')

# Reset indexing
df_iot = df_iot.reset_index(drop=True)

print(f"✅ IoT Healthcare Dataset Loaded : {len(df_iot)} rows")

# ================= HASH FUNCTION =================

def hash_data(row):
    return hashlib.sha256(
        str(row.values).encode()
    ).hexdigest()

df_iot["Data_Hash"] = df_iot.apply(hash_data, axis=1)

# ================= BLOCK WAIT FUNCTION =================

def wait_for_new_block(w3, last_block, timeout=20):

    start = time.time()

    while True:

        current_block = w3.eth.block_number

        if current_block > last_block:
            return w3.eth.get_block(current_block)

        if time.time() - start > timeout:
            print("⚠ Timeout → Using Current Block")
            return w3.eth.get_block(current_block)

        time.sleep(0.5)

# ================= INITIAL VARIABLES =================

prev_hashrate = 1

difficulty = 1

block_times = []

alpha_values = []

miners = random.randint(5, 10)

# Latest blockchain state
block = w3.eth.get_block('latest')

last_timestamp = block.timestamp

last_block_number = block.number

# Storage
results = []

print("\n🚀 STARTING EA-ADCF SYSTEM\n")

# =========================================================
# MAIN LOOP
# =========================================================

for i in range(min(2000, len(df_iot))):

    row = df_iot.iloc[i]

    # =====================================================
    # VALIDATE HEALTHCARE DATA
    # =====================================================

    if pd.isna(row["Heart Rate (bpm)"]) \
       or pd.isna(row["Temperature"]) \
       or pd.isna(row["Blood Pressure (mmHg)"]):

        print(f"⚠ Skipping Empty Row {i}")
        continue

    # =====================================================
    # WAIT FOR NEXT BLOCK
    # =====================================================

    block = wait_for_new_block(w3, last_block_number)

    last_block_number = block.number

    # =====================================================
    # BLOCK TIME MODEL
    # BTt = tcurrent - tprevious
    # =====================================================

    raw_bt = block.timestamp - last_timestamp

    last_timestamp = block.timestamp

    # =====================================================
    # PERTURBED BLOCK TIME MODEL
    # =====================================================

    noise = random.uniform(0.6, 1.6)

    trend = 1 + 0.2 * np.sin(len(block_times))

    bt = max(0.1, raw_bt * noise * trend)

    # =====================================================
    # BLOCK TIME VARIANCE
    # =====================================================

    block_times.append(bt)

    if len(block_times) > WINDOW_SIZE:
        block_times.pop(0)

    bt_variance = (
        np.var(block_times)
        if len(block_times) > 1
        else 0
    )

    # =====================================================
    # HEALTHCARE IoT DATA
    # =====================================================

    heart_rate = float(row["Heart Rate (bpm)"])

    temperature = float(row["Temperature"])

    bp = row["Blood Pressure (mmHg)"]

    device_id = row["Device ID"]

    data_hash = row["Data_Hash"]

    # =====================================================
    # MINER DYNAMICS MODEL
    # =====================================================

    miners = max(
        1,
        miners + random.choice([-1, 0, 1])
    )

    # =====================================================
    # MINER HASHRATE MODEL
    # =====================================================

    miner_hashrates = [
        random.uniform(0.8, 1.2)
        for _ in range(miners)
    ]

    total_hashrate = sum(miner_hashrates)

    # =====================================================
    # ADAPTIVE ALPHA MODEL
    # =====================================================

    scaled_variance = np.tanh(bt_variance * 5)

    alpha = (
        alpha_min
        + (alpha_max - alpha_min)
        * scaled_variance
    )

    alpha_values.append(alpha)

    if len(alpha_values) > WINDOW_SIZE:
        alpha_values.pop(0)

    # =====================================================
    # ALPHA VARIANCE
    # =====================================================

    alpha_variance = (
        np.var(alpha_values)
        if len(alpha_values) > 1
        else 0
    )

    # =====================================================
    # ADAPTIVE EWMA HASHRATE ESTIMATION
    # =====================================================

    predicted_hash = (
        alpha * total_hashrate
        + (1 - alpha) * prev_hashrate
    )

    prev_hashrate = predicted_hash

    # =====================================================
    # ENERGY CONSUMPTION MODEL
    # =====================================================

    network_load = random.uniform(0.5, 1.5)

    energy = (
        predicted_hash
        * bt
        * ENERGY_SCALE
        * network_load
        * 1000
    )

    # =====================================================
    # ENERGY NORMALIZATION
    # =====================================================

    energy_ratio = min(energy / 10, 1)

    # =====================================================
    # PREDICTED BLOCK TIME
    # =====================================================

    predicted_time = (
        difficulty
        / (predicted_hash + 1e-6)
    )

    # =====================================================
    # ENERGY-AWARE DIFFICULTY ADJUSTMENT
    # =====================================================

    difficulty = (
        difficulty
        * (TARGET_BLOCK_TIME / predicted_time)
        * (1 - beta * energy_ratio)
    )

    # =====================================================
    # STORE RESULTS
    # =====================================================

    results.append([
        block.number,
        bt,
        bt_variance,
        alpha,
        alpha_variance,
        predicted_hash,
        energy,
        difficulty,
        miners,
        heart_rate,
        temperature,
        bp,
        device_id,
        data_hash
    ])

    # =====================================================
    # CONSOLE OUTPUT
    # =====================================================

    print(
        f"Block {block.number} | "
        f"BT {bt:.2f} | "
        f"Var_BT {bt_variance:.3f} | "
        f"α {alpha:.3f} | "
        f"Var_α {alpha_variance:.4f} | "
        f"HR {heart_rate} | "
        f"Temp {temperature} | "
        f"BP {bp} | "
        f"Miners {miners} | "
        f"Energy {energy:.2f} | "
        f"Diff {difficulty:.3f}"
    )

# =========================================================
# SAVE RESULTS
# =========================================================

df_results = pd.DataFrame(results, columns=[

    "Block",
    "Block Time",
    "BT_Variance",
    "Alpha",
    "Alpha_Variance",
    "Hashrate",
    "Energy",
    "Difficulty",
    "Miners",
    "HeartRate",
    "Temperature",
    "BloodPressure",
    "DeviceID",
    "DataHash"
])

df_results.to_csv(
    "single_node_iot_results.csv",
    index=False
)

print("\n✅ CSV Results Saved")

# =========================================================
# GRAPHS
# =========================================================

# ================= BLOCK TIME =================

plt.figure()
plt.plot(df_results["Block Time"])
plt.title("Block Time Stability")
plt.xlabel("Iteration")
plt.ylabel("Block Time")
plt.grid()
plt.savefig("block_time.png")

# ================= BLOCK TIME VS TARGET =================

plt.figure()
plt.plot(df_results["Block Time"], label="Block Time")

plt.axhline(
    y=TARGET_BLOCK_TIME,
    linestyle='--',
    label="Target BT"
)

plt.legend()
plt.title("Block Time vs Target")
plt.grid()
plt.savefig("bt_vs_target.png")

# ================= BLOCK TIME VARIANCE =================

plt.figure()
plt.plot(df_results["BT_Variance"])
plt.title("Block Time Variance")
plt.grid()
plt.savefig("bt_variance.png")

# ================= ADAPTIVE ALPHA =================

plt.figure()
plt.plot(df_results["Alpha"])
plt.title("Adaptive Alpha")
plt.grid()
plt.savefig("alpha.png")

# ================= ALPHA VARIANCE =================

plt.figure()
plt.plot(df_results["Alpha_Variance"])
plt.title("Alpha Variance")
plt.grid()
plt.savefig("alpha_variance.png")

# ================= DIFFICULTY =================

plt.figure()
plt.plot(df_results["Difficulty"])
plt.title("Difficulty Adjustment")
plt.grid()
plt.savefig("difficulty.png")

# ================= ENERGY =================

plt.figure()
plt.plot(df_results["Energy"])
plt.title("Energy Consumption")
plt.grid()
plt.savefig("energy.png")

# ================= ENERGY VS DIFFICULTY =================

plt.figure()

plt.plot(
    df_results["Energy"],
    label="Energy"
)

plt.plot(
    df_results["Difficulty"],
    label="Difficulty"
)

plt.legend()

plt.title("Energy vs Difficulty")

plt.grid()

plt.savefig("energy_vs_difficulty.png")

# ================= ALPHA VS VARIANCE =================

plt.figure()

plt.scatter(
    df_results["BT_Variance"],
    df_results["Alpha"]
)

plt.title("Alpha vs Block Time Variance")

plt.xlabel("BT Variance")

plt.ylabel("Alpha")

plt.grid()

plt.savefig("alpha_vs_bt_variance.png")

# ================= HEALTHCARE IoT SIGNALS =================

plt.figure()

plt.plot(
    df_results["HeartRate"],
    label="Heart Rate"
)

plt.plot(
    df_results["Temperature"],
    label="Temperature"
)

plt.legend()

plt.title("Healthcare IoT Signals")

plt.grid()

plt.savefig("healthcare_signals.png")

# =========================================================
# SHOW ALL PLOTS
# =========================================================

plt.show()

print("\n🎉 EA-ADCF SYSTEM EXECUTION COMPLETED")