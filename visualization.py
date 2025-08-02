import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import os

class PredictionVisualizer:
    """Visualize prediction results"""
    
    def __init__(self):
        self.predictions = None
        self.summary = None
        self.energy_report = None
        
    def load_results(self):
        """Load prediction results"""
        print("📊 Loading prediction results...")
        
        # Load predictions
        with open('results/predictions_5_years.json', 'r') as f:
            self.predictions = json.load(f)
            
        # Load summary
        with open('results/prediction_summary.json', 'r') as f:
            self.summary = json.load(f)
            
        # Load energy report
        with open('results/energy_potential_report.json', 'r') as f:
            self.energy_report = json.load(f)
            
        print("✅ Results loaded successfully")
        
    def plot_regional_predictions(self, region_name, save_dir='plots/regions'):
        """Plot predictions for a specific region"""
        os.makedirs(save_dir, exist_ok=True)
        
        if region_name not in self.predictions['predictions']:
            print(f"❌ Region {region_name} not found")
            return
            
        region_data = self.predictions['predictions'][region_name]
        predictions = region_data['predictions']
        dates = pd.date_range(
            start=self.predictions['metadata']['prediction_start'],
            periods=self.predictions['metadata']['prediction_days'],
            freq='D'
        )
        
        # Create figure with subplots
        fig, axes = plt.subplots(3, 1, figsize=(12, 10))
        fig.suptitle(f'5-Year Weather Predictions for {region_name}', fontsize=16)
        
        # Plot radiation
        if 'radiasi' in predictions:
            ax = axes[0]
            values = predictions['radiasi']
            ax.plot(dates, values, alpha=0.7, linewidth=0.5)
            ax.set_ylabel('Solar Radiation\n(kWh/m²/day)')
            ax.set_title('Solar Radiation Prediction')
            ax.grid(True, alpha=0.3)
            
            # Add monthly average
            df = pd.DataFrame({'date': dates, 'value': values})
            df['month'] = df['date'].dt.to_period('M')
            monthly_avg = df.groupby('month')['value'].mean()
            ax.plot(monthly_avg.index.to_timestamp(), monthly_avg.values, 
                   color='red', linewidth=2, label='Monthly Average')
            ax.legend()
            
        # Plot wind
        if 'angin' in predictions:
            ax = axes[1]
            values = predictions['angin']
            ax.plot(dates, values, alpha=0.7, linewidth=0.5, color='green')
            ax.set_ylabel('Wind Speed\n(m/s)')
            ax.set_title('Wind Speed Prediction')
            ax.grid(True, alpha=0.3)
            
            # Add monthly average
            df = pd.DataFrame({'date': dates, 'value': values})
            df['month'] = df['date'].dt.to_period('M')
            monthly_avg = df.groupby('month')['value'].mean()
            ax.plot(monthly_avg.index.to_timestamp(), monthly_avg.values, 
                   color='darkgreen', linewidth=2, label='Monthly Average')
            ax.legend()
            
        # Plot rainfall
        if 'hujan' in predictions:
            ax = axes[2]
            values = predictions['hujan']
            ax.plot(dates, values, alpha=0.7, linewidth=0.5, color='blue')
            ax.set_ylabel('Rainfall\n(mm/day)')
            ax.set_title('Rainfall Prediction')
            ax.set_xlabel('Date')
            ax.grid(True, alpha=0.3)
            
            # Add monthly total
            df = pd.DataFrame({'date': dates, 'value': values})
            df['month'] = df['date'].dt.to_period('M')
            monthly_total = df.groupby('month')['value'].sum()
            ax2 = ax.twinx()
            ax2.bar(monthly_total.index.to_timestamp(), monthly_total.values, 
                   alpha=0.3, width=20, label='Monthly Total')
            ax2.set_ylabel('Monthly Total (mm)')
            ax2.legend(loc='upper right')
            
        plt.tight_layout()
        
        # Save plot
        filename = f"{save_dir}/{region_name.replace(' ', '_')}_predictions.png"
        plt.savefig(filename, dpi=150)
        plt.close()
        
        print(f"✅ Saved plot: {filename}")
        
    def plot_energy_potential_map(self):
        """Plot energy potential summary"""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle('Energy Potential Analysis - 62 Regions', fontsize=16)
        
        # PLTS potential
        ax = axes[0]
        plts_data = self.energy_report['energy_potential']['PLTS']
        regions = list(plts_data.keys())
        capacity_factors = [data['capacity_factor'] for data in plts_data.values()]
        
        # Sort by capacity factor
        sorted_indices = np.argsort(capacity_factors)[::-1]
        top_20_indices = sorted_indices[:20]
        
        ax.barh([regions[i] for i in top_20_indices],
                [capacity_factors[i] for i in top_20_indices])
        ax.set_xlabel('Capacity Factor')
        ax.set_title('Top 20 Regions - Solar Potential')
        ax.grid(True, alpha=0.3)
        
        # PLTB potential
        ax = axes[1]
        pltb_data = self.energy_report['energy_potential']['PLTB']
        wind_speeds = [data['avg_wind_speed'] for data in pltb_data.values()]
        
        # Sort by wind speed
        sorted_indices = np.argsort(wind_speeds)[::-1]
        top_20_indices = sorted_indices[:20]
        
        ax.barh([regions[i] for i in top_20_indices],
                [wind_speeds[i] for i in top_20_indices])
        ax.set_xlabel('Average Wind Speed (m/s)')
        ax.set_title('Top 20 Regions - Wind Potential')
        ax.grid(True, alpha=0.3)
        
        # PLTA potential
        ax = axes[2]
        plta_data = self.energy_report['energy_potential']['PLTA']
        rainfall = [data['avg_daily_rainfall'] for data in plta_data.values()]
        
        # Sort by rainfall
        sorted_indices = np.argsort(rainfall)[::-1]
        top_20_indices = sorted_indices[:20]
        
        ax.barh([regions[i] for i in top_20_indices],
                [rainfall[i] for i in top_20_indices])
        ax.set_xlabel('Average Daily Rainfall (mm)')
        ax.set_title('Top 20 Regions - Hydro Potential')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('plots/energy_potential_analysis.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        print("✅ Saved energy potential analysis plot")
        
    def plot_provincial_summary(self):
        """Plot summary by province"""
        # Organize by province
        provincial_data = {}
        
        for region_name, region_data in self.summary['regions'].items():
            province = region_data['provinsi']
            if province not in provincial_data:
                provincial_data[province] = {
                    'regions': [],
                    'radiasi': [],
                    'angin': [],
                    'hujan': []
                }
                
            provincial_data[province]['regions'].append(region_name)
            
            stats = region_data.get('statistics', {})
            if 'radiasi' in stats:
                provincial_data[province]['radiasi'].append(stats['radiasi']['mean'])
            if 'angin' in stats:
                provincial_data[province]['angin'].append(stats['angin']['mean'])
            if 'hujan' in stats:
                provincial_data[province]['hujan'].append(stats['hujan']['mean'])
                
        # Create summary DataFrame
        summary_data = []
        for province, data in provincial_data.items():
            summary_data.append({
                'Province': province,
                'Regions': len(data['regions']),
                'Avg_Radiation': np.mean(data['radiasi']) if data['radiasi'] else 0,
                'Avg_Wind': np.mean(data['angin']) if data['angin'] else 0,
                'Avg_Rainfall': np.mean(data['hujan']) if data['hujan'] else 0
            })
            
        df_summary = pd.DataFrame(summary_data)
        df_summary = df_summary.sort_values('Regions', ascending=False)
        
        # Plot
        fig, ax = plt.subplots(figsize=(10, 6))
        
        x = np.arange(len(df_summary))
        width = 0.25
        
        ax.bar(x - width, df_summary['Avg_Radiation'], width, label='Radiation (kWh/m²/day)')
        ax.bar(x, df_summary['Avg_Wind'], width, label='Wind Speed (m/s)')
        ax.bar(x + width, df_summary['Avg_Rainfall'], width, label='Rainfall (mm/day)')
        
        ax.set_xlabel('Province')
        ax.set_ylabel('Average Values')
        ax.set_title('Provincial Weather Averages - 5 Year Predictions')
        ax.set_xticks(x)
        ax.set_xticklabels(df_summary['Province'], rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('plots/provincial_summary.png', dpi=150)
        plt.close()
        
        print("✅ Saved provincial summary plot")
        
    def generate_report(self):
        """Generate a comprehensive report"""
        report_lines = []
        report_lines.append("=" * 80)
        report_lines.append("5-YEAR WEATHER PREDICTION REPORT")
        report_lines.append("62 Regions in Indonesia (3T Areas)")
        report_lines.append("=" * 80)
        report_lines.append(f"\nGenerated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append(f"Prediction Period: {self.predictions['metadata']['prediction_start']} to {self.predictions['metadata']['prediction_end']}")
        report_lines.append(f"Total Days: {self.predictions['metadata']['prediction_days']}")
        report_lines.append(f"Total Regions: {self.predictions['metadata']['total_regions']}")
        
        # Energy potential summary
        report_lines.append("\n" + "=" * 80)
        report_lines.append("ENERGY POTENTIAL SUMMARY")
        report_lines.append("=" * 80)
        
        # Count potential levels
        potential_counts = {'PLTS': {}, 'PLTB': {}, 'PLTA': {}}
        
        for energy_type in ['PLTS', 'PLTB', 'PLTA']:
            high = medium = low = 0
            for region_data in self.energy_report['energy_potential'][energy_type].values():
                potential = region_data['potential']
                if potential == 'High':
                    high += 1
                elif potential == 'Medium':
                    medium += 1
                else:
                    low += 1
                    
            potential_counts[energy_type] = {'High': high, 'Medium': medium, 'Low': low}
            
        # Print summary
        for energy_type, counts in potential_counts.items():
            report_lines.append(f"\n{energy_type}:")
            report_lines.append(f"  High Potential: {counts['High']} regions")
            report_lines.append(f"  Medium Potential: {counts['Medium']} regions")
            report_lines.append(f"  Low Potential: {counts['Low']} regions")
            
        # Top regions by energy type
        report_lines.append("\n" + "=" * 80)
        report_lines.append("TOP 10 REGIONS BY ENERGY POTENTIAL")
        report_lines.append("=" * 80)
        
        # PLTS
        report_lines.append("\n☀️ SOLAR ENERGY (PLTS):")
        plts_sorted = sorted(self.energy_report['energy_potential']['PLTS'].items(),
                           key=lambda x: x[1]['capacity_factor'], reverse=True)[:10]
        for i, (region, data) in enumerate(plts_sorted, 1):
            report_lines.append(f"  {i}. {region}: {data['capacity_factor']:.1%} capacity factor, {data['avg_radiation']:.2f} kWh/m²/day")
            
        # PLTB
        report_lines.append("\n💨 WIND ENERGY (PLTB):")
        pltb_sorted = sorted(self.energy_report['energy_potential']['PLTB'].items(),
                           key=lambda x: x[1]['avg_wind_speed'], reverse=True)[:10]
        for i, (region, data) in enumerate(pltb_sorted, 1):
            report_lines.append(f"  {i}. {region}: {data['avg_wind_speed']:.1f} m/s average, {data['capacity_factor']:.1%} capacity factor")
            
        # PLTA
        report_lines.append("\n💧 HYDRO ENERGY (PLTA):")
        plta_sorted = sorted(self.energy_report['energy_potential']['PLTA'].items(),
                           key=lambda x: x[1]['avg_daily_rainfall'], reverse=True)[:10]
        for i, (region, data) in enumerate(plta_sorted, 1):
            report_lines.append(f"  {i}. {region}: {data['avg_daily_rainfall']:.1f} mm/day average, {data['total_rainfall_5y']:.0f} mm total")
            
        # Save report
        report_path = 'results/final_report.txt'
        with open(report_path, 'w') as f:
            f.write('\n'.join(report_lines))
            
        print(f"✅ Saved final report to {report_path}")
        
        # Also print to console
        print("\n" + '\n'.join(report_lines))


def main():
    """Main visualization pipeline"""
    print("🎨 Starting Prediction Visualization")
    print("=" * 60)
    
    # Initialize visualizer
    viz = PredictionVisualizer()
    
    # Load results
    viz.load_results()
    
    # Create visualizations
    print("\n📊 Creating visualizations...")
    
    # Plot energy potential
    viz.plot_energy_potential_map()
    
    # Plot provincial summary
    viz.plot_provincial_summary()
    
    # Plot sample regions
    sample_regions = ['Nias', 'Kupang', 'Jayawijaya', 'Donggala', 'Kepulauan Mentawai']
    print("\n📈 Plotting sample regions...")
    for region in sample_regions:
        try:
            viz.plot_regional_predictions(region)
        except Exception as e:
            print(f"  ❌ Error plotting {region}: {e}")
            
    # Generate final report
    print("\n📄 Generating final report...")
    viz.generate_report()
    
    print("\n" + "=" * 60)
    print("✅ VISUALIZATION COMPLETE!")
    print("=" * 60)


if __name__ == "__main__":
    main()