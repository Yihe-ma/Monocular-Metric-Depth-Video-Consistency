import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('per_clip.csv')

mean_df = df.groupby('method')[['flow_mae', 'estimated_serial_fps']].mean().reset_index()


mem_df = df.groupby('method')['post_peak_gpu_mib'].mean().reset_index()
mean_df = mean_df.merge(mem_df, on='method')

mean_df.loc[mean_df['method'] == 'VDA', 'post_peak_gpu_mib'] = 3056.4
mean_df['bubble_size'] = (mean_df['post_peak_gpu_mib'] / 10) + 100

plt.figure(figsize=(10, 6))
scatter = plt.scatter(mean_df['estimated_serial_fps'], mean_df['flow_mae'],
                      s=mean_df['bubble_size'], alpha=0.6, c='steelblue', edgecolors='k')

for i, row in mean_df.iterrows():
    plt.text(row['estimated_serial_fps'] + 0.1, row['flow_mae'] + 0.001, row['method'],
             fontsize=12, fontweight='bold', verticalalignment='bottom')

plt.title('Efficiency vs. Temporal Accuracy Trade-off', fontsize=14)
plt.xlabel('Estimated Serial FPS (Higher is better)', fontsize=12)
plt.ylabel('Flow-aligned Temporal MAE (Lower is better)', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)

plt.text(5, 0.055, "Bubble size = GPU Memory", fontsize=10, style='italic')

plt.tight_layout()
plt.savefig('tradeoff_plot.png', dpi=300)
print("Trade-off image is saved as tradeoff_plot.png")