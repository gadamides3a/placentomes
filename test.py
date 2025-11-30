import re
import pandas as pd

# Read log file
with open('v1_attunet_results/nii/results.txt', 'r') as f:
    lines = f.readlines()

data = []

current_epoch = None
for line in lines:
    # Check if this line indicates the epoch number
    m_epoch = re.search(r"Epoch (\d+)", line)
    if m_epoch:
        current_epoch = int(m_epoch.group(1))

    # Check for line with val_loss and val_dice_metric (final step of epoch)
    m_metrics = re.search(
        r".*loss: ([0-9.]+) - dice_metric: ([0-9.]+) - val_loss: ([0-9.]+) - val_dice_metric: ([0-9.]+)",
        line
    )
    if m_metrics and current_epoch is not None:
        train_loss, train_dice, val_loss, val_dice = map(float, m_metrics.groups())
        data.append([current_epoch, train_loss, train_dice, val_loss, val_dice])

# Create DataFrame
df = pd.DataFrame(data, columns=['Epoch', 'Train Loss', 'Train Dice', 'Val Loss', 'Val Dice'])

# Save to Excel
output_path = 'v1_attunet_results/nii/attunet_dsc_results.xlsx'
df.to_excel(output_path, index=False)
print(f"Saved {len(df)} epochs to {output_path}")
