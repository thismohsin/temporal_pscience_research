#!/usr/bin/env python3
"""
Simplified Enhanced Political Stance Evolution Analysis Runner
Loads manifesto data and runs comprehensive evolution analysis with TextBlob
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
from simplified_enhanced_analyzer import SimplifiedEnhancedPoliticalAnalyzer
import warnings
warnings.filterwarnings('ignore')

class SimplifiedAnalysisRunner:
    """Runner for simplified enhanced political stance evolution analysis"""
    
    def __init__(self):
        """Initialize the analysis runner"""
        self.data_dir = Path('files')
        self.analyzer = SimplifiedEnhancedPoliticalAnalyzer()
        
        # Define party groups for analysis
        self.party_groups = {
            'US_DemocraticParty': {
                '2015': 'US_DemocraticParty_2016.csv',  # Using 2016 as closest to 2015
                '2020': 'US_DemocraticParty_2020.csv'
            },
            'US_RepublicanParty': {
                '2015': 'US_RepublicanParty_2016.csv',  # Using 2016 as closest to 2015
                '2020': 'US_RepublicanParty_2020.csv'
            },
            'DE_CDUParty': {
                '2015': 'DE_CDUParty_2017.csv',  # Using 2017 as closest to 2015
                '2020': 'DE_CDUParty_2021.csv'
            },
            'DE_SDPParty': {
                '2015': 'DE_SDPParty_2017.csv',  # Using 2017 as closest to 2015
                '2020': 'DE_SDPParty_2021.csv'
            }
        }
    
    def load_manifesto_data(self, filename):
        """Load manifesto data from CSV file"""
        file_path = self.data_dir / filename
        
        if not file_path.exists():
            print(f"Warning: File {filename} not found")
            return pd.DataFrame()
        
        try:
            # Load CSV with proper encoding
            df = pd.read_csv(file_path, encoding='utf-8')
            
            # Basic data cleaning
            df = df.dropna(subset=['text'])  # Remove rows without text
            
            print(f"Loaded {filename}: {len(df)} rows")
            return df
            
        except Exception as e:
            print(f"Error loading {filename}: {e}")
            return pd.DataFrame()
    
    def analyze_party_evolution(self, party_name):
        """Analyze evolution for a specific party"""
        print(f"\n{'='*60}")
        print(f"ANALYZING PARTY EVOLUTION: {party_name}")
        print(f"{'='*60}")
        
        party_files = self.party_groups[party_name]
        
        # Load data for both time periods
        data_2015 = self.load_manifesto_data(party_files['2015'])
        data_2020 = self.load_manifesto_data(party_files['2020'])
        
        if data_2015.empty or data_2020.empty:
            print(f"Warning: Insufficient data for {party_name}")
            return None
        
        # Prepare data for analysis
        party_data = {
            '2015': data_2015,
            '2020': data_2020
        }
        
        # Run enhanced evolution analysis
        print(f"Running enhanced evolution analysis for {party_name}...")
        evolution_data = self.analyzer.analyze_party_evolution(party_data)
        
        # Generate comprehensive report
        time_period = f"{party_files['2015'].split('_')[-1].split('.')[0]}-{party_files['2020'].split('_')[-1].split('.')[0]}"
        report = self.analyzer.generate_evolution_report(evolution_data, party_name, time_period)
        
        # Save report
        report_filename = f"{party_name}_evolution_report.json"
        self.analyzer.save_report(report, report_filename)
        
        # Create visualizations
        viz_path = self.analyzer.create_visualizations(evolution_data, party_name)
        
        # Print summary
        self.print_evolution_summary(report)
        
        return report
    
    def print_evolution_summary(self, report):
        """Print a summary of evolution findings"""
        print(f"\n{'='*60}")
        print(f"EVOLUTION SUMMARY: {report['party']}")
        print(f"{'='*60}")
        
        overall = report['overall_evolution']
        print(f"Time Period: {report['time_period']}")
        print(f"Overall Direction: {overall['overall_direction'].title()}")
        print(f"Most Changed Policy: {overall['most_changed_policy']}")
        print(f"Least Changed Policy: {overall['least_changed_policy']}")
        
        print(f"\nSentiment Shifts:")
        sentiment = overall['total_sentiment_shift']
        print(f"  Positive: {sentiment['positive']:.3f}")
        print(f"  Negative: {sentiment['negative']:.3f}")
        print(f"  Neutral: {sentiment['neutral']:.3f}")
        
        print(f"\nPolicy-Specific Changes:")
        for policy_area, evolution in report['policy_specific_analysis'].items():
            sentiment_shift = evolution['sentiment_shift']['positive_change']
            frequency_change = evolution['frequency_change']['frequency_change']
            print(f"  {policy_area.title()}:")
            print(f"    Sentiment Shift: {sentiment_shift:.3f}")
            print(f"    Frequency Change: {frequency_change:.3f}")
        
        print(f"\nKey Insights:")
        insights = report['key_insights']
        print(f"  Most Positive Policy: {insights['sentiment_evolution']['most_positive_policy']}")
        print(f"  Most Negative Policy: {insights['sentiment_evolution']['most_negative_policy']}")
        print(f"  Most Attention Gain: {insights['policy_attention_shifts']['most_attention_gain']}")
        print(f"  Most Attention Loss: {insights['policy_attention_shifts']['most_attention_loss']}")
        print(f"  Most Consistent: {insights['stance_consistency']['most_consistent']}")
        print(f"  Least Consistent: {insights['stance_consistency']['least_consistent']}")
    
    def run_comprehensive_analysis(self):
        """Run comprehensive analysis for all parties"""
        print("SIMPLIFIED ENHANCED POLITICAL STANCE EVOLUTION ANALYSIS")
        print("=" * 60)
        print("Using TextBlob for enhanced frequency + sentiment analysis")
        print("Processing German and English manifesto texts...")
        print("=" * 60)
        
        all_reports = {}
        
        # Analyze each party
        for party_name in self.party_groups.keys():
            try:
                report = self.analyze_party_evolution(party_name)
                if report:
                    all_reports[party_name] = report
            except Exception as e:
                print(f"Error analyzing {party_name}: {e}")
                continue
        
        # Generate comparative analysis
        if len(all_reports) > 1:
            self.generate_comparative_analysis(all_reports)
        
        print(f"\n{'='*60}")
        print("ANALYSIS COMPLETED!")
        print(f"Reports saved in: {self.analyzer.output_dir}")
        print(f"{'='*60}")
        
        return all_reports
    
    def generate_comparative_analysis(self, all_reports):
        """Generate comparative analysis across parties"""
        print(f"\n{'='*60}")
        print("COMPARATIVE ANALYSIS ACROSS PARTIES")
        print(f"{'='*60}")
        
        # Compare sentiment shifts
        sentiment_comparison = {}
        for party_name, report in all_reports.items():
            sentiment = report['overall_evolution']['total_sentiment_shift']
            sentiment_comparison[party_name] = {
                'positive_shift': sentiment['positive'],
                'negative_shift': sentiment['negative'],
                'overall_direction': report['overall_evolution']['overall_direction']
            }
        
        print("Sentiment Shift Comparison:")
        for party, data in sentiment_comparison.items():
            print(f"  {party}:")
            print(f"    Positive Shift: {data['positive_shift']:.3f}")
            print(f"    Negative Shift: {data['negative_shift']:.3f}")
            print(f"    Overall Direction: {data['overall_direction'].title()}")
        
        # Find most/least changed parties
        positive_shifts = [(party, data['positive_shift']) for party, data in sentiment_comparison.items()]
        most_progressive = max(positive_shifts, key=lambda x: x[1])
        least_progressive = min(positive_shifts, key=lambda x: x[1])
        
        print(f"\nMost Progressive Party: {most_progressive[0]} ({most_progressive[1]:.3f})")
        print(f"Least Progressive Party: {least_progressive[0]} ({least_progressive[1]:.3f})")
        
        # Save comparative analysis
        comparative_data = {
            'sentiment_comparison': sentiment_comparison,
            'most_progressive_party': most_progressive[0],
            'least_progressive_party': least_progressive[0],
            'analysis_timestamp': pd.Timestamp.now().isoformat()
        }
        
        comparative_path = self.analyzer.output_dir / 'comparative_analysis.json'
        with open(comparative_path, 'w', encoding='utf-8') as f:
            json.dump(comparative_data, f, indent=2, ensure_ascii=False)
        
        print(f"Comparative analysis saved to: {comparative_path}")
    
    def analyze_specific_policy_area(self, policy_area, party_name=None):
        """Analyze a specific policy area across parties or for a specific party"""
        print(f"\n{'='*60}")
        print(f"DETAILED ANALYSIS: {policy_area.upper()}")
        print(f"{'='*60}")
        
        if party_name:
            # Analyze specific party
            if party_name not in self.party_groups:
                print(f"Error: Party {party_name} not found")
                return
            
            report = self.analyze_party_evolution(party_name)
            if report and policy_area in report['policy_specific_analysis']:
                policy_analysis = report['policy_specific_analysis'][policy_area]
                self.print_detailed_policy_analysis(policy_analysis, policy_area, party_name)
        else:
            # Analyze across all parties
            policy_comparisons = {}
            for party_name in self.party_groups.keys():
                try:
                    report = self.analyze_party_evolution(party_name)
                    if report and policy_area in report['policy_specific_analysis']:
                        policy_comparisons[party_name] = report['policy_specific_analysis'][policy_area]
                except Exception as e:
                    print(f"Error analyzing {party_name} for {policy_area}: {e}")
                    continue
            
            self.print_policy_comparison(policy_comparisons, policy_area)
    
    def print_detailed_policy_analysis(self, policy_analysis, policy_area, party_name):
        """Print detailed analysis for a specific policy area"""
        print(f"\nDetailed Analysis: {policy_area.title()} - {party_name}")
        print("-" * 50)
        
        # Sentiment shifts
        sentiment = policy_analysis['sentiment_shift']
        print(f"Sentiment Shifts:")
        print(f"  Positive: {sentiment['positive_change']:.3f}")
        print(f"  Negative: {sentiment['negative_change']:.3f}")
        print(f"  Neutral: {sentiment['neutral_change']:.3f}")
        
        # Frequency changes
        frequency = policy_analysis['frequency_change']
        print(f"Frequency Changes:")
        print(f"  Occurrence Change: {frequency['occurrence_change']}")
        print(f"  Frequency Change: {frequency['frequency_change']:.3f}")
        
        # Stance changes
        stance_changes = policy_analysis['stance_changes']
        print(f"Stance Category Changes:")
        for stance_cat, changes in stance_changes.items():
            print(f"  {stance_cat}:")
            print(f"    Segment Change: {changes['segment_change']}")
            print(f"    Ratio 2015: {changes['segment_ratio_2015']:.3f}")
            print(f"    Ratio 2020: {changes['segment_ratio_2020']:.3f}")
    
    def print_policy_comparison(self, policy_comparisons, policy_area):
        """Print comparison of policy area across parties"""
        print(f"\nPolicy Comparison: {policy_area.title()} Across Parties")
        print("-" * 50)
        
        for party_name, analysis in policy_comparisons.items():
            print(f"\n{party_name}:")
            sentiment = analysis['sentiment_shift']
            frequency = analysis['frequency_change']
            
            print(f"  Sentiment Shift: {sentiment['positive_change']:.3f} (positive), {sentiment['negative_change']:.3f} (negative)")
            print(f"  Frequency Change: {frequency['frequency_change']:.3f}")
            
            # Find dominant stance category
            stance_changes = analysis['stance_changes']
            if stance_changes:
                dominant_stance = max(stance_changes.items(), key=lambda x: x[1]['segment_ratio_2020'])
                print(f"  Dominant Stance: {dominant_stance[0]} ({dominant_stance[1]['segment_ratio_2020']:.3f})")


def main():
    """Main execution function"""
    runner = SimplifiedAnalysisRunner()
    
    # Run comprehensive analysis
    print("Starting Simplified Enhanced Political Stance Evolution Analysis...")
    print("This analysis uses TextBlob for enhanced frequency + sentiment analysis")
    print("Processing German and English manifesto texts...")
    
    # Run full analysis
    all_reports = runner.run_comprehensive_analysis()
    
    # Optional: Run specific policy area analysis
    print("\n" + "="*60)
    print("SPECIFIC POLICY AREA ANALYSIS")
    print("="*60)
    
    # Example: Analyze economic policy across all parties
    runner.analyze_specific_policy_area('economic')
    
    # Example: Analyze healthcare for German parties
    runner.analyze_specific_policy_area('healthcare', 'DE_CDUParty')
    
    print("\nAnalysis completed! Check the results directory for detailed reports and visualizations.")


if __name__ == "__main__":
    main() 