# Enhanced Political Stance Evolution Analysis

## Overview

This system performs **enhanced political stance evolution analysis** using **RoBERTa for enhanced frequency + sentiment contextual analysis**. It analyzes political manifesto texts to track how party positions evolve over time across key policy dimensions.

## Key Features

### 🔍 **Enhanced Analysis with RoBERTa**
- **Contextual Sentiment Analysis**: Deep understanding of sentiment in political context
- **Enhanced Stance Detection**: More accurate classification using contextual embeddings
- **Confidence Scoring**: Quantified confidence in stance classifications
- **Nuanced Position Tracking**: Subtle shifts in rhetoric and framing

### 🌍 **Multilingual Support**
- **German Text Processing**: Specialized handling for German manifesto texts (DE prefix files)
- **English Text Processing**: Support for English manifesto texts (US prefix files)
- **Language Detection**: Automatic language detection and appropriate processing

### 📊 **Comprehensive Policy Analysis**
- **Economic Policy**: pro-government, pro-market, mixed approaches
- **Healthcare Policy**: pro-universal, pro-private, hybrid systems
- **Immigration Policy**: pro-expansive, pro-restrictive, comprehensive reform
- **Climate Policy**: pro-aggressive, pro-traditional, moderate transition
- **Defense Policy**: pro-diplomatic, pro-military, smart defense
- **Social Policy**: pro-progressive, pro-traditional, pluralistic
- **Education Policy**: pro-public, pro-choice, innovation-focused

## System Architecture

### Core Components

1. **EnhancedPoliticalAnalyzer** (`enhanced_political_analyzer.py`)
   - RoBERTa integration for sentiment analysis
   - Multilingual text processing
   - Comprehensive stance classification frameworks
   - Evolution metrics calculation

2. **EnhancedAnalysisRunner** (`run_enhanced_analysis.py`)
   - Data loading and preprocessing
   - Party evolution analysis
   - Comparative analysis across parties
   - Report generation and visualization

3. **Setup and Run Script** (`setup_and_run.py`)
   - Dependency installation
   - Data validation
   - Complete pipeline execution

## Installation and Setup

### Prerequisites
- Python 3.8+
- Sufficient disk space for RoBERTa models (~500MB)

### Quick Start

1. **Navigate to the test_research directory**:
   ```bash
   cd test_research
   ```

2. **Run the complete setup and analysis**:
   ```bash
   python3 setup_and_run.py
   ```

This will:
- Install all required packages (including RoBERTa)
- Download NLTK data
- Check data files
- Run comprehensive analysis

### Manual Installation

If you prefer manual installation:

1. **Install requirements**:
   ```bash
   pip install -r requirements_enhanced.txt
   ```

2. **Download NLTK data**:
   ```python
   import nltk
   nltk.download('punkt')
   nltk.download('stopwords')
   nltk.download('wordnet')
   nltk.download('averaged_perceptron_tagger')
   ```

3. **Run analysis**:
   ```bash
   python3 run_enhanced_analysis.py
   ```

## Data Structure

### Input Files
The system expects CSV files in the `files/` directory with the following structure:

```csv
text,text_en,cmp_code,eu_code
"German text here","English translation",NA,NA
```

### File Naming Convention
- `US_DemocraticParty_2020.csv` - US Democratic Party 2020 manifesto
- `DE_CDUParty_2021.csv` - German CDU Party 2021 manifesto
- `DE_SDPParty_2021.csv` - German SDP Party 2021 manifesto

## Analysis Output

### Reports Generated

1. **Evolution Reports** (`{party}_evolution_report.json`)
   - Comprehensive stance evolution analysis
   - Sentiment shift metrics
   - Policy attention changes
   - Stance consistency patterns

2. **Visualizations** (`{party}_evolution_analysis.png`)
   - Sentiment shifts by policy area
   - Topic frequency changes
   - Stance category heatmaps
   - Overall evolution summary

3. **Comparative Analysis** (`comparative_analysis.json`)
   - Cross-party sentiment comparison
   - Most/least progressive parties
   - Overall trends

### Sample Output Structure

```json
{
  "party": "DE_CDUParty",
  "time_period": "2017-2021",
  "overall_evolution": {
    "total_sentiment_shift": {
      "positive": 0.023,
      "negative": -0.015,
      "neutral": -0.008
    },
    "most_changed_policy": "climate",
    "least_changed_policy": "defense",
    "overall_direction": "progressive"
  },
  "policy_specific_analysis": {
    "economic": {
      "sentiment_shift": {
        "positive_change": 0.045,
        "negative_change": -0.032,
        "neutral_change": -0.013
      },
      "frequency_change": {
        "occurrence_change": 15,
        "frequency_change": 0.0023
      },
      "stance_changes": {
        "pro_government": {
          "segment_change": 3,
          "segment_ratio_2015": 0.25,
          "segment_ratio_2020": 0.28
        }
      }
    }
  }
}
```

## Key Analysis Features

### Enhanced Frequency + Sentiment Analysis

The system implements your proposed framework:

```python
enhanced_analysis = {
    'topic_frequency': calculate_topic_focus(text_data, policy_area),
    'sentiment_scores': get_roberta_sentiment_scores(text_data, policy_area),
    'stance_indicators': extract_stance_indicators(text_data, policy_area),
    'policy_commitments': identify_policy_commitments(text_data, policy_area),
    'contextual_analysis': perform_contextual_analysis(text_data, policy_area)
}
```

### RoBERTa Contextual Analysis

For each policy stance category:

```python
contextual_results = {
    'text': segment,
    'roberta_sentiment': get_roberta_sentiment_score(segment),
    'contextual_embedding': get_contextual_embedding(segment),
    'stance_probability': calculate_stance_probability(segment, stance_category),
    'confidence': calculate_confidence_score(segment)
}
```

### Evolution Metrics

Comprehensive shift metrics as per your framework:

```python
evolution_metrics = {
    'sentiment_shift': {
        'positive_change': analysis_2020['avg_positive'] - analysis_2015['avg_positive'],
        'negative_change': analysis_2020['avg_negative'] - analysis_2015['avg_negative'],
        'polarization': calculate_polarization_change(analysis_2015, analysis_2020)
    },
    'stance_migration': {
        'leftward_shift': calculate_leftward_movement(analysis_2015, analysis_2020),
        'rightward_shift': calculate_rightward_movement(analysis_2015, analysis_2020),
        'moderation': calculate_moderation_trend(analysis_2015, analysis_2020)
    },
    'rhetorical_evolution': {
        'new_frames': identify_new_framing_patterns(analysis_2015, analysis_2020),
        'dropped_frames': identify_dropped_patterns(analysis_2015, analysis_2020),
        'intensity_change': analysis_2020['avg_intensity'] - analysis_2015['avg_intensity']
    }
}
```

## Policy Stance Frameworks

The system implements your detailed stance frameworks for each policy area:

### Economic Policy
- **pro_government**: Progressive taxation, wealth tax, corporate regulation
- **pro_market**: Tax cuts, deregulation, free market principles
- **mixed**: Targeted relief, public-private partnerships

### Healthcare Policy
- **pro_universal**: Medicare for all, single payer, universal healthcare
- **pro_private**: Health savings accounts, market competition
- **hybrid**: Public option, affordable care act

### Immigration Policy
- **pro_expansive**: Path to citizenship, asylum protection
- **pro_restrictive**: Border wall, immigration enforcement
- **comprehensive**: Immigration reform, balanced approach

### Climate Policy
- **pro_aggressive**: Green new deal, carbon neutral, climate emergency
- **pro_traditional**: Energy independence, clean coal, domestic production
- **moderate_transition**: Clean energy innovation, carbon reduction

### Defense Policy
- **pro_diplomatic**: Diplomacy first, peaceful resolution, military restraint
- **pro_military**: Military superiority, defense spending, strong military
- **smart_defense**: Strategic defense, alliance cooperation

### Social Policy
- **pro_progressive**: Reproductive rights, marriage equality, LGBTQ+ protection
- **pro_traditional**: Religious liberty, traditional marriage, family values
- **pluralistic**: Religious accommodation, civil rights, mutual respect

### Education Policy
- **pro_public**: Public school funding, teacher pay, universal pre-k
- **pro_choice**: School choice, education vouchers, charter schools
- **innovation**: Education technology, teacher training, STEM education

## Expected Insights

The enhanced analysis provides:

1. **Sentiment Evolution**: How emotional tone changed toward specific policies
2. **Contextual Shifts**: How policy positions evolved in context
3. **Confidence Patterns**: Which positions showed most/least certainty
4. **Rhetorical Evolution**: How framing and messaging strategies changed
5. **Nuanced Position Changes**: Subtle shifts that traditional analysis might miss

## Technical Implementation

### RoBERTa Integration
- Uses `transformers` library for RoBERTa model
- Contextual sentiment analysis for each text segment
- Confidence scoring based on model predictions

### Text Processing
- Multilingual support (German/English)
- Language detection and appropriate processing
- German umlaut preservation
- Stop word removal for both languages

### Visualization
- Matplotlib and Seaborn for comprehensive charts
- Policy area comparison heatmaps
- Sentiment shift visualizations
- Evolution timeline graphs

## Troubleshooting

### Common Issues

1. **RoBERTa Model Download Issues**
   - Ensure stable internet connection
   - Check disk space (requires ~500MB)
   - Try running with `--trusted-host pypi.org --trusted-host pypi.python.org --trusted-host files.pythonhosted.org`

2. **Memory Issues**
   - Reduce batch size in RoBERTa processing
   - Process files individually if needed

3. **German Text Processing Issues**
   - Ensure proper UTF-8 encoding
   - Check for German umlaut characters

### Performance Optimization

For large datasets:
- Process files in batches
- Use GPU acceleration if available
- Implement caching for repeated analyses

## Future Enhancements

1. **Additional Language Support**: French, Spanish, Italian
2. **Advanced NLP Models**: BERT, GPT-based analysis
3. **Real-time Analysis**: Live manifesto processing
4. **Interactive Dashboards**: Web-based visualization
5. **API Integration**: RESTful API for external access

## Citation

If using this system in research, please cite:

```
Enhanced Political Stance Evolution Analysis with RoBERTa
Using enhanced frequency + sentiment contextual analysis for nuanced position tracking
```

## License

This project is for research and educational purposes. Please ensure proper attribution when using the analysis results. 