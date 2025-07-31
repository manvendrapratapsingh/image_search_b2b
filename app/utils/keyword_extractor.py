import re
import nltk
from typing import List, Set, Dict
import logging

logger = logging.getLogger(__name__)

class KeywordExtractor:
    def __init__(self):
        self.industrial_terms = {
            'materials': {
                'steel', 'stainless steel', 'carbon steel', 'aluminum', 'brass', 'copper', 'iron',
                'plastic', 'pvc', 'abs', 'nylon', 'polyethylene', 'polypropylene', 'acetal',
                'wood', 'oak', 'pine', 'plywood', 'mdf', 'hardwood', 'softwood',
                'ceramic', 'porcelain', 'glass', 'fiberglass', 'composite',
                'rubber', 'silicone', 'vinyl', 'leather', 'fabric',
                'titanium', 'zinc', 'nickel', 'chrome', 'galvanized'
            },
            
            'products': {
                'screw', 'bolt', 'nut', 'washer', 'nail', 'rivet', 'fastener', 'anchor',
                'container', 'box', 'case', 'tray', 'bin', 'storage', 'crate',
                'pallet', 'drum', 'barrel', 'tank', 'vessel',
                'pipe', 'tube', 'fitting', 'valve', 'coupling', 'elbow', 'tee',
                'bearing', 'gear', 'pulley', 'belt', 'chain', 'sprocket',
                'plate', 'sheet', 'bar', 'rod', 'beam', 'angle', 'channel',
                'tool', 'wrench', 'hammer', 'drill', 'bit', 'blade',
                'gasket', 'seal', 'o-ring', 'hose', 'cable', 'wire',
                'bracket', 'clamp', 'clip', 'mount', 'support'
            },
            
            'shapes': {
                'round', 'circular', 'square', 'rectangular', 'hexagonal', 'octagonal',
                'cylindrical', 'conical', 'spherical', 'flat', 'curved', 'straight',
                'threaded', 'smooth', 'ridged', 'grooved', 'perforated', 'knurled',
                'hollow', 'solid', 'tapered', 'flanged', 'beveled'
            },
            
            'properties': {
                'heavy duty', 'lightweight', 'corrosion resistant', 'heat resistant',
                'chemical resistant', 'waterproof', 'insulated', 'conductive',
                'magnetic', 'non-magnetic', 'precision', 'standard', 'metric',
                'imperial', 'fine thread', 'coarse thread'
            },
            
            'finishes': {
                'polished', 'brushed', 'anodized', 'painted', 'coated', 'plated',
                'zinc plated', 'chrome plated', 'nickel plated', 'powder coated',
                'black oxide', 'plain', 'natural', 'mill finish'
            }
        }
        
        self.all_terms = set()
        for category in self.industrial_terms.values():
            self.all_terms.update(category)
    
    def extract_keywords(self, text: str, max_keywords: int = 10) -> List[str]:
        if not text:
            return []
        
        text = text.lower().strip()
        
        # Extract noun phrases
        noun_phrases = self._extract_noun_phrases(text)
        
        # Extract single important words
        single_words = self._extract_single_words(text)
        
        # Extract compound terms
        compound_terms = self._extract_compound_terms(text)
        
        # Combine and score all candidates
        candidates = {}
        
        for phrase in noun_phrases:
            candidates[phrase] = self._score_keyword(phrase, text)
        
        for word in single_words:
            if word not in candidates:
                candidates[word] = self._score_keyword(word, text)
        
        for term in compound_terms:
            candidates[term] = self._score_keyword(term, text)
        
        # Sort by score and return top keywords
        sorted_keywords = sorted(candidates.items(), key=lambda x: x[1], reverse=True)
        
        keywords = [kw for kw, score in sorted_keywords if score > 0.1][:max_keywords]
        
        return keywords
    
    def _extract_noun_phrases(self, text: str) -> List[str]:
        try:
            import nltk
            from nltk.tokenize import word_tokenize
            from nltk.tag import pos_tag
            from nltk.chunk import ne_chunk
            
            # Download required NLTK data if not present
            try:
                nltk.data.find('tokenizers/punkt')
            except LookupError:
                nltk.download('punkt', quiet=True)
            
            try:
                nltk.data.find('taggers/averaged_perceptron_tagger')
            except LookupError:
                nltk.download('averaged_perceptron_tagger', quiet=True)
            
            tokens = word_tokenize(text)
            pos_tags = pos_tag(tokens)
            
            noun_phrases = []
            current_phrase = []
            
            for word, pos in pos_tags:
                if pos.startswith('NN') or pos.startswith('JJ'):
                    current_phrase.append(word)
                else:
                    if len(current_phrase) >= 2:
                        phrase = ' '.join(current_phrase)
                        if len(phrase) > 3:
                            noun_phrases.append(phrase)
                    current_phrase = []
            
            if len(current_phrase) >= 2:
                phrase = ' '.join(current_phrase)
                if len(phrase) > 3:
                    noun_phrases.append(phrase)
            
            return noun_phrases
            
        except Exception as e:
            logger.warning(f"NLTK processing failed: {e}")
            return self._simple_noun_phrase_extraction(text)
    
    def _simple_noun_phrase_extraction(self, text: str) -> List[str]:
        words = re.findall(r'\b\w+\b', text.lower())
        phrases = []
        
        for i in range(len(words) - 1):
            if i < len(words) - 2:
                three_word = ' '.join(words[i:i+3])
                if any(term in three_word for term in self.all_terms):
                    phrases.append(three_word)
            
            two_word = ' '.join(words[i:i+2])
            if any(term in two_word for term in self.all_terms):
                phrases.append(two_word)
        
        return phrases
    
    def _extract_single_words(self, text: str) -> List[str]:
        words = re.findall(r'\b\w+\b', text.lower())
        
        important_words = []
        for word in words:
            if len(word) > 3 and word in self.all_terms:
                important_words.append(word)
        
        return list(set(important_words))
    
    def _extract_compound_terms(self, text: str) -> List[str]:
        compounds = []
        text_lower = text.lower()
        
        # Look for known compound terms
        compound_patterns = [
            r'stainless steel', r'carbon steel', r'galvanized steel',
            r'heavy duty', r'light weight', r'heat treated',
            r'corrosion resistant', r'chemical resistant',
            r'fine thread', r'coarse thread', r'machine screw',
            r'cap screw', r'set screw', r'socket head',
            r'hex head', r'pan head', r'flat head',
            r'zinc plated', r'chrome plated', r'black oxide'
        ]
        
        for pattern in compound_patterns:
            matches = re.findall(pattern, text_lower)
            compounds.extend(matches)
        
        return list(set(compounds))
    
    def _score_keyword(self, keyword: str, text: str) -> float:
        score = 0.0
        keyword_lower = keyword.lower()
        
        # Base score for industrial relevance
        for category, terms in self.industrial_terms.items():
            if any(term in keyword_lower for term in terms):
                if category == 'products':
                    score += 1.0
                elif category == 'materials':
                    score += 0.8
                elif category == 'shapes':
                    score += 0.6
                elif category == 'properties':
                    score += 0.7
                elif category == 'finishes':
                    score += 0.5
        
        # Length bonus for compound terms
        if len(keyword.split()) > 1:
            score += 0.3
        
        # Frequency in text
        frequency = text.lower().count(keyword_lower)
        score += min(frequency * 0.1, 0.3)
        
        # Technical term bonus
        technical_indicators = ['grade', 'type', 'class', 'standard', 'spec']
        if any(indicator in keyword_lower for indicator in technical_indicators):
            score += 0.2
        
        return score
    
    def filter_keywords(self, keywords: List[str], min_length: int = 3) -> List[str]:
        filtered = []
        seen = set()
        
        for keyword in keywords:
            if len(keyword) >= min_length and keyword.lower() not in seen:
                filtered.append(keyword)
                seen.add(keyword.lower())
        
        return filtered
    
    def enhance_keywords_with_synonyms(self, keywords: List[str]) -> List[str]:
        synonym_map = {
            'screw': ['fastener', 'bolt'],
            'container': ['box', 'bin', 'storage'],
            'steel': ['metal', 'iron'],
            'plastic': ['polymer', 'synthetic'],
            'round': ['circular', 'cylindrical'],
            'flat': ['plate', 'sheet']
        }
        
        enhanced = keywords.copy()
        
        for keyword in keywords:
            if keyword in synonym_map:
                for synonym in synonym_map[keyword]:
                    if synonym not in enhanced:
                        enhanced.append(synonym)
        
        return enhanced[:15]