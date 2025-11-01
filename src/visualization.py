import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

class Visualization:
    def __init__(self):
        plt.style.use('default')
    
    def plot_confidence_histograms(self, csv_file, output_file):
        """Create confidence score histograms for each model"""
        df = pd.read_csv(f"../results/{csv_file}")
        models = df['model'].unique()
        
        plt.figure(figsize=(12, 6))
        
        for i, model in enumerate(models, 1):
            plt.subplot(1, len(models), i)
            model_data = df[df['model'] == model]
            plt.hist(model_data['confidence'], bins=30, alpha=0.7, edgecolor='black', color='skyblue')
            plt.title(f'{model.upper()} - Confidence Distribution', fontsize=14, fontweight='bold')
            plt.xlabel('Confidence Score', fontsize=12)
            plt.ylabel('Frequency', fontsize=12)
            plt.grid(True, alpha=0.3)
            
            # Add statistics
            mean_conf = model_data['confidence'].mean()
            plt.axvline(mean_conf, color='red', linestyle='--', label=f'Mean: {mean_conf:.3f}')
            plt.legend()
        
        plt.tight_layout()
        os.makedirs('../results', exist_ok=True)
        plt.savefig(f"../results/{output_file}", dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved histograms to {output_file}")
    
    def plot_performance_comparison(self, csv_file, output_file):
        """Create performance comparison charts"""
        df = pd.read_csv(f"../results/{csv_file}")
        
        # FPS Comparison
        plt.figure(figsize=(10, 6))
        
        for i, video in enumerate(df['video'].unique(), 1):
            plt.subplot(1, 2, i)
            video_data = df[df['video'] == video]
            plt.bar(video_data['model'], video_data['fps'], color=['lightcoral', 'lightgreen'])
            plt.title(f'FPS - {video}', fontweight='bold')
            plt.ylabel('Frames Per Second')
            plt.grid(True, alpha=0.3)
            
            # Add value labels on bars
            for j, v in enumerate(video_data['fps']):
                plt.text(j, v + 0.1, str(v), ha='center', va='bottom')
        
        plt.tight_layout()
        os.makedirs('../results', exist_ok=True)
        plt.savefig(f"../results/{output_file}", dpi=300, bbox_inches='tight')
        plt.close()