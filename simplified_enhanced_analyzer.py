#!/usr/bin/env python3
"""
Simplified Enhanced Political Stance Evolution Analyzer
Analyzes political manifesto text using enhanced frequency + sentiment analysis
with alternative sentiment analysis methods (TextBlob) for nuanced position tracking.
"""

import pandas as pd
import numpy as np
from textblob import TextBlob
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.stem import WordNetLemmatizer
import json
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)
except:
    pass

class SimplifiedEnhancedPoliticalAnalyzer:
    """
    Simplified Enhanced Political Stance Evolution Analyzer
    Uses TextBlob for sentiment analysis instead of RoBERTa
    """
    
    def __init__(self):
        """Initialize the analyzer with stance frameworks"""
        self.policy_areas = ['economic', 'healthcare', 'immigration', 'climate', 'defense', 'social', 'education']
        
        # Initialize text processing
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
        # Add German stop words
        german_stop_words = {
            'der', 'die', 'das', 'den', 'dem', 'des', 'ein', 'eine', 'einer', 'eines',
            'und', 'oder', 'aber', 'dass', 'wenn', 'dann', 'auch', 'noch', 'nur',
            'sehr', 'viel', 'mehr', 'weniger', 'groß', 'klein', 'gut', 'schlecht',
            'neu', 'alt', 'jung', 'alt', 'neu', 'modern', 'traditionell'
        }
        self.stop_words.update(german_stop_words)
        
        # Define stance frameworks (your detailed frameworks)
        self.stance_frameworks = {
            'economic': self._get_economic_stances(),
            'healthcare': self._get_healthcare_stances(),
            'immigration': self._get_immigration_stances(),
            'climate': self._get_climate_stances(),
            'defense': self._get_defense_stances(),
            'social': self._get_social_stances(),
            'education': self._get_education_stances()
        }
        
        # Create output directory
        self.output_dir = Path('results')
        self.output_dir.mkdir(exist_ok=True)
    
    def _get_economic_stances(self):
        """Economic policy stance framework"""
        return {
            'pro_government': {
                'policy_keywords': ['progressive taxation', 'wealth tax', 'minimum wage increase', 
                                  'corporate regulation', 'antitrust', 'public investment',
                                  'progressiver steuern', 'vermögenssteuer', 'mindestlohn erhöhung',
                                  'unternehmensregulierung', 'kartellrecht', 'öffentliche investitionen'],
                'sentiment_indicators': ['corporations must pay fair share', 'inequality crisis',
                                       'government should ensure', 'regulate big business',
                                       'unternehmen müssen fairen anteil zahlen', 'ungleichheitskrise',
                                       'regierung sollte sicherstellen', 'großunternehmen regulieren'],
                'commitment_verbs': ['will raise', 'must regulate', 'guarantee', 'ensure redistribution',
                                   'wird erhöhen', 'muss regulieren', 'garantieren', 'umverteilung sicherstellen']
            },
            'pro_market': {
                'policy_keywords': ['tax cuts', 'deregulation', 'free market', 'small business', 
                                  'job creators', 'economic freedom',
                                  'steuersenkungen', 'deregulierung', 'freier markt', 'kleinunternehmen',
                                  'arbeitsplatzschaffung', 'wirtschaftsfreiheit'],
                'sentiment_indicators': ['government overreach', 'bureaucratic burden', 'free enterprise',
                                       'competitive markets', 'regierungsübergriff', 'bürokratische last',
                                       'freies unternehmertum', 'wettbewerbsmärkte'],
                'commitment_verbs': ['will cut', 'eliminate regulations', 'unleash', 'reduce government',
                                   'wird kürzen', 'regulierungen abschaffen', 'freisetzen', 'regierung reduzieren']
            },
            'mixed': {
                'policy_keywords': ['targeted relief', 'public-private partnership', 'smart regulation',
                                  'balanced approach', 'economic growth',
                                  'gezielte entlastung', 'öffentlich-private partnerschaft', 'intelligente regulierung',
                                  'ausgewogener ansatz', 'wirtschaftswachstum'],
                'sentiment_indicators': ['responsible fiscal policy', 'sustainable growth', 'pragmatic solutions',
                                       'verantwortungsvolle finanzpolitik', 'nachhaltiges wachstum', 'pragmatische lösungen'],
                'commitment_verbs': ['will reform', 'modernize', 'improve efficiency',
                                   'wird reformieren', 'modernisieren', 'effizienz verbessern']
            }
        }
    
    def _get_healthcare_stances(self):
        """Healthcare policy stance framework"""
        return {
            'pro_universal': {
                'policy_keywords': ['medicare for all', 'single payer', 'universal healthcare',
                                  'healthcare as right', 'government insurance',
                                  'medicare für alle', 'einzahler', 'universelle gesundheitsversorgung',
                                  'gesundheitsversorgung als recht', 'regierungsversicherung'],
                'sentiment_indicators': ['healthcare crisis', 'insurance companies profit', 'moral obligation',
                                       'basic human right', 'gesundheitskrise', 'versicherungsunternehmen profitieren',
                                       'moralische verpflichtung', 'grundlegendes menschenrecht'],
                'commitment_verbs': ['guarantee coverage', 'expand medicare', 'ensure access',
                                   'abdeckung garantieren', 'medicare erweitern', 'zugang sicherstellen']
            },
            'pro_private': {
                'policy_keywords': ['health savings accounts', 'market competition', 'consumer choice',
                                  'private insurance', 'personal responsibility',
                                  'gesundheitssparkonten', 'marktwettbewerb', 'verbraucherauswahl',
                                  'private versicherung', 'persönliche verantwortung'],
                'sentiment_indicators': ['government takeover', 'doctor-patient relationship', 'innovation',
                                       'quality care', 'regierungsübernahme', 'arzt-patient-beziehung',
                                       'innovation', 'qualitätsversorgung'],
                'commitment_verbs': ['preserve choice', 'protect doctors', 'maintain quality',
                                   'auswahl bewahren', 'ärzte schützen', 'qualität erhalten']
            },
            'hybrid': {
                'policy_keywords': ['public option', 'affordable care act', 'insurance marketplace',
                                  'coverage expansion', 'healthcare reform',
                                  'öffentliche option', 'affordable care act', 'versicherungsmarktplatz',
                                  'abdeckungserweiterung', 'gesundheitsreform'],
                'sentiment_indicators': ['accessible healthcare', 'affordable options', 'improved system',
                                       'zugängliche gesundheitsversorgung', 'erschwingliche optionen', 'verbessertes system'],
                'commitment_verbs': ['strengthen ACA', 'expand access', 'reduce costs',
                                   'ACA stärken', 'zugang erweitern', 'kosten reduzieren']
            }
        }
    
    def _get_immigration_stances(self):
        """Immigration policy stance framework"""
        return {
            'pro_expansive': {
                'policy_keywords': ['path to citizenship', 'asylum protection', 'family reunification',
                                  'dreamer protection', 'refugee resettlement',
                                  'weg zur staatsbürgerschaft', 'asylschutz', 'familienzusammenführung',
                                  'dreamer-schutz', 'flüchtlingsansiedlung'],
                'sentiment_indicators': ['nation of immigrants', 'humanitarian obligation', 'economic benefits',
                                       'diversity strength', 'einwanderernation', 'humanitäre verpflichtung',
                                       'wirtschaftliche vorteile', 'diversitätsstärke'],
                'commitment_verbs': ['welcome immigrants', 'protect dreamers', 'expand visas',
                                   'einwanderer willkommen heißen', 'dreamer schützen', 'visa erweitern']
            },
            'pro_restrictive': {
                'policy_keywords': ['border wall', 'immigration enforcement', 'merit-based system',
                                  'national security', 'illegal immigration',
                                  'grenzmauer', 'einwanderungsdurchsetzung', 'leistungsbasiertes system',
                                  'nationale sicherheit', 'illegale einwanderung'],
                'sentiment_indicators': ['border crisis', 'national sovereignty', 'rule of law',
                                       'american workers first', 'grenzkrise', 'nationale souveränität',
                                       'rechtsstaatlichkeit', 'amerikanische arbeiter zuerst'],
                'commitment_verbs': ['secure border', 'enforce laws', 'stop illegal entry',
                                   'grenze sichern', 'gesetze durchsetzen', 'illegalen eintritt stoppen']
            },
            'comprehensive': {
                'policy_keywords': ['immigration reform', 'border security and pathways', 'earned legalization',
                                  'modernize system', 'einwanderungsreform', 'grenzsicherheit und wege',
                                  'verdiente legalisierung', 'system modernisieren'],
                'sentiment_indicators': ['broken system', 'balanced approach', 'practical solutions',
                                       'kaputtes system', 'ausgewogener ansatz', 'praktische lösungen'],
                'commitment_verbs': ['reform system', 'balance security', 'create pathways',
                                   'system reformieren', 'sicherheit ausbalancieren', 'wege schaffen']
            }
        }
    
    def _get_climate_stances(self):
        """Climate policy stance framework"""
        return {
            'pro_aggressive': {
                'policy_keywords': ['green new deal', 'carbon neutral', 'renewable energy transition',
                                  'climate emergency', 'fossil fuel phase out',
                                  'grüner neuer deal', 'kohlenstoffneutral', 'erneuerbare energiewende',
                                  'klimanotstand', 'fossile brennstoffe auslaufen'],
                'sentiment_indicators': ['existential threat', 'climate crisis', 'urgent action needed',
                                       'environmental justice', 'existentielle bedrohung', 'klimakrise',
                                       'dringende maßnahmen erforderlich', 'umweltgerechtigkeit'],
                'commitment_verbs': ['eliminate emissions', 'ban fracking', 'transform energy system',
                                   'emissionen eliminieren', 'fracking verbieten', 'energiesystem transformieren']
            },
            'pro_traditional': {
                'policy_keywords': ['energy independence', 'clean coal', 'natural gas', 'domestic production',
                                  'energy jobs', 'energieunabhängigkeit', 'saubere kohle', 'erdgas',
                                  'inländische produktion', 'energiearbeitsplätze'],
                'sentiment_indicators': ['job-killing regulations', 'energy costs', 'american energy',
                                       'economic impact', 'arbeitsplatzvernichtende regulierungen', 'energiekosten',
                                       'amerikanische energie', 'wirtschaftliche auswirkungen'],
                'commitment_verbs': ['unleash energy', 'roll back regulations', 'protect jobs',
                                   'energie freisetzen', 'regulierungen zurücknehmen', 'arbeitsplätze schützen']
            },
            'moderate_transition': {
                'policy_keywords': ['clean energy innovation', 'carbon reduction', 'energy efficiency',
                                  'climate adaptation', 'sustainable development',
                                  'saubere energieinnovation', 'kohlenstoffreduktion', 'energieeffizienz',
                                  'klimaanpassung', 'nachhaltige entwicklung'],
                'sentiment_indicators': ['technological solutions', 'balanced approach', 'economic opportunity',
                                       'technologische lösungen', 'ausgewogener ansatz', 'wirtschaftliche chance'],
                'commitment_verbs': ['invest in innovation', 'reduce emissions', 'modernize grid',
                                   'in innovation investieren', 'emissionen reduzieren', 'netz modernisieren']
            }
        }
    
    def _get_defense_stances(self):
        """Defense policy stance framework"""
        return {
            'pro_diplomatic': {
                'policy_keywords': ['diplomacy first', 'peaceful resolution', 'military restraint',
                                  'defense cuts', 'end forever wars',
                                  'diplomatie zuerst', 'friedliche lösung', 'militärische zurückhaltung',
                                  'verteidigungskürzungen', 'ewige kriege beenden'],
                'sentiment_indicators': ['military industrial complex', 'diplomatic solutions', 'peace building',
                                       'human cost of war', 'militärisch-industrieller komplex', 'diplomatische lösungen',
                                       'friedensaufbau', 'menschliche kriegskosten'],
                'commitment_verbs': ['end conflicts', 'reduce military', 'prioritize diplomacy',
                                   'konflikte beenden', 'militär reduzieren', 'diplomatie priorisieren']
            },
            'pro_military': {
                'policy_keywords': ['military superiority', 'defense spending', 'strong military',
                                  'national security', 'deterrence',
                                  'militärische überlegenheit', 'verteidigungsausgaben', 'starkes militär',
                                  'nationale sicherheit', 'abschreckung'],
                'sentiment_indicators': ['peace through strength', 'military readiness', 'protect america',
                                       'global leadership', 'frieden durch stärke', 'militärische bereitschaft',
                                       'amerika schützen', 'globale führung'],
                'commitment_verbs': ['strengthen military', 'increase defense', 'maintain superiority',
                                   'militär stärken', 'verteidigung erhöhen', 'überlegenheit erhalten']
            },
            'smart_defense': {
                'policy_keywords': ['strategic defense', 'alliance cooperation', 'targeted missions',
                                  'defense efficiency', 'multilateral security',
                                  'strategische verteidigung', 'allianzzusammenarbeit', 'zielgerichtete missionen',
                                  'verteidigungseffizienz', 'multilaterale sicherheit'],
                'sentiment_indicators': ['strategic priorities', 'alliance strength', 'measured response',
                                       'strategische prioritäten', 'allianzstärke', 'maßvolle reaktion'],
                'commitment_verbs': ['modernize forces', 'strengthen alliances', 'focus resources',
                                   'streitkräfte modernisieren', 'allianzen stärken', 'ressourcen fokussieren']
            }
        }
    
    def _get_social_stances(self):
        """Social policy stance framework"""
        return {
            'pro_progressive': {
                'policy_keywords': ['reproductive rights', 'marriage equality', 'lgbtq+ protection',
                                  'gender equality', 'secular governance',
                                  'reproduktionsrechte', 'ehegleichheit', 'lgbtq+-schutz',
                                  'geschlechtergleichheit', 'säkulare regierungsführung'],
                'sentiment_indicators': ['fundamental rights', 'equality for all', 'personal freedom',
                                       'discrimination is wrong', 'grundrechte', 'gleichheit für alle',
                                       'persönliche freiheit', 'diskriminierung ist falsch'],
                'commitment_verbs': ['protect choice', 'ensure equality', 'defend rights',
                                   'auswahl schützen', 'gleichheit sicherstellen', 'rechte verteidigen']
            },
            'pro_traditional': {
                'policy_keywords': ['religious liberty', 'traditional marriage', 'family values',
                                  'conscience protection', 'parental rights',
                                  'religionsfreiheit', 'traditionelle ehe', 'familienwerte',
                                  'gewissensschutz', 'elternrechte'],
                'sentiment_indicators': ['moral foundation', 'religious freedom', 'family structure',
                                       'cultural heritage', 'moralische grundlage', 'religionsfreiheit',
                                       'familienstruktur', 'kulturerbe'],
                'commitment_verbs': ['protect faith', 'defend life', 'preserve values',
                                   'glauben schützen', 'leben verteidigen', 'werte bewahren']
            },
            'pluralistic': {
                'policy_keywords': ['religious accommodation', 'civil rights', 'mutual respect',
                                  'balanced approach', 'constitutional rights',
                                  'religiöse unterbringung', 'bürgerrechte', 'gegenseitiger respekt',
                                  'ausgewogener ansatz', 'verfassungsrechte'],
                'sentiment_indicators': ['diverse society', 'respectful dialogue', 'constitutional balance',
                                       'vielfältige gesellschaft', 'respektvoller dialog', 'verfassungsgleichgewicht'],
                'commitment_verbs': ['balance rights', 'protect all', 'respect differences',
                                   'rechte ausbalancieren', 'alle schützen', 'unterschiede respektieren']
            }
        }
    
    def _get_education_stances(self):
        """Education policy stance framework"""
        return {
            'pro_public': {
                'policy_keywords': ['public school funding', 'teacher pay', 'universal pre-k',
                                  'free college', 'student debt relief',
                                  'öffentliche schulfinanzierung', 'lehrerbezahlung', 'universelle vorschule',
                                  'kostenloses college', 'studentenschuldenentlastung'],
                'sentiment_indicators': ['education as right', 'invest in teachers', 'public good',
                                       'equal opportunity', 'bildung als recht', 'in lehrer investieren',
                                       'öffentliches gut', 'gleiche chance'],
                'commitment_verbs': ['fund schools', 'support teachers', 'expand access',
                                   'schulen finanzieren', 'lehrer unterstützen', 'zugang erweitern']
            },
            'pro_choice': {
                'policy_keywords': ['school choice', 'education vouchers', 'charter schools',
                                  'parental rights', 'educational freedom',
                                  'schulwahl', 'bildungsgutscheine', 'charter-schulen',
                                  'elternrechte', 'bildungsfreiheit'],
                'sentiment_indicators': ['failing schools', 'parental control', 'competition improves quality',
                                       'educational opportunity', 'versagende schulen', 'elterliche kontrolle',
                                       'wettbewerb verbessert qualität', 'bildungschance'],
                'commitment_verbs': ['expand choice', 'empower parents', 'create options',
                                   'auswahl erweitern', 'eltern stärken', 'optionen schaffen']
            },
            'innovation': {
                'policy_keywords': ['education technology', 'teacher training', 'school improvement',
                                  'workforce development', 'stem education',
                                  'bildungstechnologie', 'lehrerausbildung', 'schulverbesserung',
                                  'arbeitskräfteentwicklung', 'mint-bildung'],
                'sentiment_indicators': ['21st century skills', 'innovative teaching', 'student success',
                                       '21. jahrhundert fähigkeiten', 'innovatives lehren', 'studentenerfolg'],
                'commitment_verbs': ['modernize education', 'improve outcomes', 'prepare students',
                                   'bildung modernisieren', 'ergebnisse verbessern', 'studenten vorbereiten']
            }
        }
    
    def clean_text(self, text, language='auto'):
        """Clean and preprocess text"""
        if pd.isna(text):
            return ""
        
        text = str(text).lower()
        
        # Detect language (simple heuristic)
        if language == 'auto':
            german_indicators = ['der', 'die', 'das', 'und', 'für', 'mit', 'von', 'zu', 'in', 'auf']
            german_count = sum(1 for word in text.split() if word in german_indicators)
            language = 'german' if german_count > 5 else 'english'
        
        # Remove special characters but keep German umlauts
        if language == 'german':
            text = re.sub(r'[^a-zäöüß\s]', ' ', text)
        else:
            text = re.sub(r'[^a-z\s]', ' ', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def get_textblob_sentiment(self, text_segment):
        """Get TextBlob sentiment score for text segment"""
        try:
            # Clean text for analysis
            cleaned_text = self.clean_text(text_segment)
            if len(cleaned_text.split()) < 3:  # Too short for meaningful analysis
                return {'positive': 0.5, 'negative': 0.5, 'neutral': 0.0}
            
            # Get sentiment analysis using TextBlob
            blob = TextBlob(text_segment)
            polarity = blob.sentiment.polarity
            subjectivity = blob.sentiment.subjectivity
            
            # Map polarity to positive/negative scores
            if polarity > 0:
                positive_score = (polarity + 1) / 2
                negative_score = 1 - positive_score
            else:
                negative_score = (-polarity + 1) / 2
                positive_score = 1 - negative_score
            
            # Neutral score based on subjectivity
            neutral_score = 1 - subjectivity
            
            return {
                'positive': positive_score,
                'negative': negative_score,
                'neutral': neutral_score,
                'polarity': polarity,
                'subjectivity': subjectivity
            }
                
        except Exception as e:
            print(f"Error in TextBlob sentiment analysis: {e}")
            return {'positive': 0.5, 'negative': 0.5, 'neutral': 0.0}
    
    def extract_policy_segments(self, text_data, policy_area, stance_category):
        """Extract text segments relevant to specific policy stance"""
        stance_framework = self.stance_frameworks[policy_area][stance_category]
        
        # Get keywords and indicators
        keywords = stance_framework['policy_keywords']
        indicators = stance_framework['sentiment_indicators']
        
        # Combine all search terms
        search_terms = keywords + indicators
        
        relevant_segments = []
        
        # Process text data (could be DataFrame or string)
        if isinstance(text_data, pd.DataFrame):
            text_column = 'text' if 'text' in text_data.columns else 'text_en'
            texts = text_data[text_column].dropna()
        else:
            texts = [text_data] if isinstance(text_data, str) else text_data
        
        for text in texts:
            if pd.isna(text):
                continue
                
            cleaned_text = self.clean_text(text)
            
            # Split into sentences
            sentences = sent_tokenize(text)
            
            for sentence in sentences:
                cleaned_sentence = self.clean_text(sentence)
                
                # Check if sentence contains any search terms
                for term in search_terms:
                    if term.lower() in cleaned_sentence:
                        relevant_segments.append({
                            'original': sentence,
                            'cleaned': cleaned_sentence,
                            'matched_term': term,
                            'policy_area': policy_area,
                            'stance_category': stance_category
                        })
                        break
        
        return relevant_segments
    
    def calculate_topic_frequency(self, text_data, policy_area):
        """Calculate topic frequency for policy area"""
        stance_framework = self.stance_frameworks[policy_area]
        
        # Get all keywords from all stance categories
        all_keywords = []
        for stance_category in stance_framework:
            all_keywords.extend(stance_framework[stance_category]['policy_keywords'])
        
        # Count occurrences
        if isinstance(text_data, pd.DataFrame):
            text_column = 'text' if 'text' in text_data.columns else 'text_en'
            texts = text_data[text_column].dropna()
        else:
            texts = [text_data] if isinstance(text_data, str) else text_data
        
        total_occurrences = 0
        total_words = 0
        
        for text in texts:
            if pd.isna(text):
                continue
                
            cleaned_text = self.clean_text(text)
            words = cleaned_text.split()
            total_words += len(words)
            
            for keyword in all_keywords:
                total_occurrences += cleaned_text.count(keyword.lower())
        
        return {
            'total_occurrences': total_occurrences,
            'total_words': total_words,
            'frequency': total_occurrences / max(total_words, 1)
        }
    
    def enhanced_classify_stance(self, text_data, policy_area):
        """Enhanced stance classification with TextBlob sentiment"""
        stance_framework = self.stance_frameworks[policy_area]
        
        # Calculate topic frequency
        topic_frequency = self.calculate_topic_frequency(text_data, policy_area)
        
        # Analyze each stance category
        stance_analyses = {}
        sentiment_scores = []
        
        for stance_category in stance_framework:
            # Extract relevant segments
            segments = self.extract_policy_segments(text_data, policy_area, stance_category)
            
            # Analyze segments with TextBlob
            segment_analyses = []
            for segment in segments:
                textblob_sentiment = self.get_textblob_sentiment(segment['original'])
                sentiment_scores.append(textblob_sentiment)
                
                analysis = {
                    'text': segment['original'],
                    'cleaned': segment['cleaned'],
                    'matched_term': segment['matched_term'],
                    'textblob_sentiment': textblob_sentiment,
                    'stance_category': stance_category,
                    'policy_area': policy_area
                }
                segment_analyses.append(analysis)
            
            stance_analyses[stance_category] = segment_analyses
        
        # Calculate overall sentiment
        if sentiment_scores:
            avg_sentiment = {
                'positive': np.mean([s['positive'] for s in sentiment_scores]),
                'negative': np.mean([s['negative'] for s in sentiment_scores]),
                'neutral': np.mean([s['neutral'] for s in sentiment_scores])
            }
        else:
            avg_sentiment = {'positive': 0.5, 'negative': 0.5, 'neutral': 0.0}
        
        return {
            'topic_frequency': topic_frequency,
            'sentiment_scores': avg_sentiment,
            'stance_analyses': stance_analyses,
            'policy_area': policy_area
        }
    
    def calculate_evolution_metrics(self, stance_2015, stance_2020, policy_area):
        """Calculate evolution metrics between two time periods"""
        
        # Sentiment shift
        sentiment_shift = {
            'positive_change': stance_2020['sentiment_scores']['positive'] - stance_2015['sentiment_scores']['positive'],
            'negative_change': stance_2020['sentiment_scores']['negative'] - stance_2015['sentiment_scores']['negative'],
            'neutral_change': stance_2020['sentiment_scores']['neutral'] - stance_2015['sentiment_scores']['neutral']
        }
        
        # Topic frequency change
        frequency_change = {
            'occurrence_change': stance_2020['topic_frequency']['total_occurrences'] - stance_2015['topic_frequency']['total_occurrences'],
            'frequency_change': stance_2020['topic_frequency']['frequency'] - stance_2015['topic_frequency']['frequency']
        }
        
        # Stance category analysis
        stance_changes = {}
        for stance_category in self.stance_frameworks[policy_area].keys():
            segments_2015 = len(stance_2015['stance_analyses'].get(stance_category, []))
            segments_2020 = len(stance_2020['stance_analyses'].get(stance_category, []))
            
            stance_changes[stance_category] = {
                'segment_change': segments_2020 - segments_2015,
                'segment_ratio_2015': segments_2015 / max(sum(len(s) for s in stance_2015['stance_analyses'].values()), 1),
                'segment_ratio_2020': segments_2020 / max(sum(len(s) for s in stance_2020['stance_analyses'].values()), 1)
            }
        
        return {
            'sentiment_shift': sentiment_shift,
            'frequency_change': frequency_change,
            'stance_changes': stance_changes,
            'policy_area': policy_area
        }
    
    def analyze_party_evolution(self, party_files):
        """Analyze party evolution across all policy areas"""
        evolution_report = {}
        
        for policy_area in self.policy_areas:
            # Get stance analysis for each time period
            stance_2015 = self.enhanced_classify_stance(party_files.get('2015', pd.DataFrame()), policy_area)
            stance_2020 = self.enhanced_classify_stance(party_files.get('2020', pd.DataFrame()), policy_area)
            
            # Calculate evolution metrics
            evolution = self.calculate_evolution_metrics(stance_2015, stance_2020, policy_area)
            evolution_report[policy_area] = evolution
        
        return evolution_report
    
    def generate_evolution_report(self, evolution_data, party_name, time_period):
        """Generate comprehensive evolution report"""
        
        # Calculate overall metrics
        total_sentiment_shift = {
            'positive': np.mean([evolution_data[area]['sentiment_shift']['positive_change'] for area in evolution_data]),
            'negative': np.mean([evolution_data[area]['sentiment_shift']['negative_change'] for area in evolution_data]),
            'neutral': np.mean([evolution_data[area]['sentiment_shift']['neutral_change'] for area in evolution_data])
        }
        
        # Find most changed policy areas
        frequency_changes = {area: evolution_data[area]['frequency_change']['frequency_change'] 
                           for area in evolution_data}
        most_changed = max(frequency_changes.items(), key=lambda x: abs(x[1]))
        least_changed = min(frequency_changes.items(), key=lambda x: abs(x[1]))
        
        report = {
            'party': party_name,
            'time_period': time_period,
            'overall_evolution': {
                'total_sentiment_shift': total_sentiment_shift,
                'most_changed_policy': most_changed[0],
                'least_changed_policy': least_changed[0],
                'overall_direction': 'progressive' if total_sentiment_shift['positive'] > 0 else 'conservative'
            },
            'policy_specific_analysis': evolution_data,
            'key_insights': {
                'sentiment_evolution': self._analyze_sentiment_evolution(evolution_data),
                'policy_attention_shifts': self._analyze_policy_attention_shifts(evolution_data),
                'stance_consistency': self._analyze_stance_consistency(evolution_data)
            }
        }
        
        return report
    
    def _analyze_sentiment_evolution(self, evolution_data):
        """Analyze sentiment evolution patterns"""
        positive_shifts = [evolution_data[area]['sentiment_shift']['positive_change'] for area in evolution_data]
        negative_shifts = [evolution_data[area]['sentiment_shift']['negative_change'] for area in evolution_data]
        
        return {
            'avg_positive_shift': np.mean(positive_shifts),
            'avg_negative_shift': np.mean(negative_shifts),
            'most_positive_policy': max(evolution_data.items(), key=lambda x: x[1]['sentiment_shift']['positive_change'])[0],
            'most_negative_policy': max(evolution_data.items(), key=lambda x: x[1]['sentiment_shift']['negative_change'])[0]
        }
    
    def _analyze_policy_attention_shifts(self, evolution_data):
        """Analyze policy attention shifts"""
        frequency_changes = {area: evolution_data[area]['frequency_change']['frequency_change'] 
                           for area in evolution_data}
        
        return {
            'increased_attention': [area for area, change in frequency_changes.items() if change > 0],
            'decreased_attention': [area for area, change in frequency_changes.items() if change < 0],
            'most_attention_gain': max(frequency_changes.items(), key=lambda x: x[1])[0],
            'most_attention_loss': min(frequency_changes.items(), key=lambda x: x[1])[0]
        }
    
    def _analyze_stance_consistency(self, evolution_data):
        """Analyze stance consistency patterns"""
        consistency_scores = {}
        
        for policy_area, evolution in evolution_data.items():
            stance_changes = evolution['stance_changes']
            total_segments_2015 = sum(stance_changes[cat]['segment_ratio_2015'] for cat in stance_changes)
            total_segments_2020 = sum(stance_changes[cat]['segment_ratio_2020'] for cat in stance_changes)
            
            # Calculate consistency as similarity between time periods
            if total_segments_2015 > 0 and total_segments_2020 > 0:
                consistency = 1 - abs(total_segments_2020 - total_segments_2015) / max(total_segments_2015, total_segments_2020)
            else:
                consistency = 0.0
            
            consistency_scores[policy_area] = consistency
        
        return {
            'most_consistent': max(consistency_scores.items(), key=lambda x: x[1])[0],
            'least_consistent': min(consistency_scores.items(), key=lambda x: x[1])[0],
            'consistency_scores': consistency_scores
        }
    
    def save_report(self, report, filename):
        """Save evolution report to file"""
        report_path = self.output_dir / filename
        
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print(f"Report saved to: {report_path}")
        return report_path
    
    def create_visualizations(self, evolution_data, party_name):
        """Create visualizations for evolution analysis"""
        
        # Sentiment shift visualization
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f'Political Evolution Analysis: {party_name}', fontsize=16)
        
        # Sentiment shifts
        areas = list(evolution_data.keys())
        positive_shifts = [evolution_data[area]['sentiment_shift']['positive_change'] for area in areas]
        negative_shifts = [evolution_data[area]['sentiment_shift']['negative_change'] for area in areas]
        
        axes[0, 0].bar(areas, positive_shifts, color='green', alpha=0.7, label='Positive Shift')
        axes[0, 0].bar(areas, negative_shifts, color='red', alpha=0.7, label='Negative Shift')
        axes[0, 0].set_title('Sentiment Shifts by Policy Area')
        axes[0, 0].set_ylabel('Sentiment Change')
        axes[0, 0].tick_params(axis='x', rotation=45)
        axes[0, 0].legend()
        
        # Frequency changes
        frequency_changes = [evolution_data[area]['frequency_change']['frequency_change'] for area in areas]
        axes[0, 1].bar(areas, frequency_changes, color='blue', alpha=0.7)
        axes[0, 1].set_title('Topic Frequency Changes')
        axes[0, 1].set_ylabel('Frequency Change')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Stance changes heatmap
        stance_data = []
        stance_categories = []
        for area in areas:
            stance_changes = evolution_data[area]['stance_changes']
            for stance_cat in stance_changes:
                if stance_cat not in stance_categories:
                    stance_categories.append(stance_cat)
                stance_data.append(stance_changes[stance_cat]['segment_change'])
        
        # Reshape data for heatmap - handle different numbers of stance categories
        if len(stance_data) == len(areas) * len(stance_categories):
            stance_matrix = np.array(stance_data).reshape(len(areas), len(stance_categories))
        else:
            # Create a simpler visualization if reshape fails
            stance_matrix = np.zeros((len(areas), len(stance_categories)))
            for i, area in enumerate(areas):
                stance_changes = evolution_data[area]['stance_changes']
                for j, stance_cat in enumerate(stance_categories):
                    if stance_cat in stance_changes:
                        stance_matrix[i, j] = stance_changes[stance_cat]['segment_change']
        
        im = axes[1, 0].imshow(stance_matrix, cmap='RdYlBu', aspect='auto')
        axes[1, 0].set_title('Stance Category Changes')
        axes[1, 0].set_xticks(range(len(stance_categories)))
        axes[1, 0].set_xticklabels(stance_categories, rotation=45)
        axes[1, 0].set_yticks(range(len(areas)))
        axes[1, 0].set_yticklabels(areas)
        plt.colorbar(im, ax=axes[1, 0])
        
        # Overall evolution summary
        total_positive = sum(positive_shifts)
        total_negative = sum(negative_shifts)
        total_frequency = sum(frequency_changes)
        
        summary_text = f"""
        Overall Evolution Summary:
        
        Total Positive Sentiment Shift: {total_positive:.3f}
        Total Negative Sentiment Shift: {total_negative:.3f}
        Total Frequency Change: {total_frequency:.3f}
        
        Overall Direction: {'Progressive' if total_positive > total_negative else 'Conservative'}
        """
        
        axes[1, 1].text(0.1, 0.5, summary_text, transform=axes[1, 1].transAxes, 
                        fontsize=10, verticalalignment='center')
        axes[1, 1].set_title('Evolution Summary')
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        
        # Save visualization
        viz_path = self.output_dir / f'{party_name}_evolution_analysis.png'
        plt.savefig(viz_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Visualization saved to: {viz_path}")
        return viz_path


if __name__ == "__main__":
    # Initialize analyzer
    analyzer = SimplifiedEnhancedPoliticalAnalyzer()
    print("Simplified Enhanced Political Analyzer initialized with TextBlob integration!") 